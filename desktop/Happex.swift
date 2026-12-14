import AppKit
import WebKit

final class HappexApp: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate, WKDownloadDelegate {
    private let address = URL(string: "http://localhost:8585/")!
    private var window: NSWindow!
    private var web: WKWebView!
    private var recovery: NSView!
    private var status: NSTextField!
    private var didTryStartup = false
    private var retryTimer: Timer?

    func applicationDidFinishLaunching(_ notification: Notification) {
        makeMenu()
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1140, height: 770),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = "Happex"
        window.minSize = NSSize(width: 680, height: 460)
        window.isReleasedWhenClosed = false
        window.center()
        window.setFrameAutosaveName("Happex")
        web = WKWebView()
        web.navigationDelegate = self
        web.uiDelegate = self
        window.contentView = web
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        reload()
    }

    private func makeMenu() {
        let menu = NSMenu()
        let appItem = NSMenuItem()
        menu.addItem(appItem)
        appItem.submenu = NSMenu()
        appItem.submenu?.addItem(withTitle: "Quit Happex", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let edit = NSMenu(title: "Edit")
        for (title, action, key) in [
            ("Cut", #selector(NSText.cut(_:)), "x"), ("Copy", #selector(NSText.copy(_:)), "c"),
            ("Paste", #selector(NSText.paste(_:)), "v"), ("Select All", #selector(NSText.selectAll(_:)), "a")
        ] {
            edit.addItem(withTitle: title, action: action, keyEquivalent: key)
        }
        let editItem = NSMenuItem()
        editItem.submenu = edit
        menu.addItem(editItem)
        let viewItem = NSMenuItem()
        let view = NSMenu(title: "View")
        let reloadItem = view.addItem(withTitle: "Reload Chat", action: #selector(reload), keyEquivalent: "r")
        reloadItem.target = self
        viewItem.submenu = view
        menu.addItem(viewItem)
        NSApp.mainMenu = menu
    }

    @objc private func reload() {
        web.load(URLRequest(url: address, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 8))
    }

    @objc private func retry() {
        didTryStartup = false
        reload()
    }

    private func showOffline(_ message: String) {
        if recovery == nil {
            recovery = NSView()
            status = NSTextField(labelWithString: "")
            status.alignment = .center
            let title = NSTextField(labelWithString: "Happex is offline")
            title.font = .systemFont(ofSize: 23, weight: .semibold)
            let button = NSButton(title: "Retry", target: self, action: #selector(retry))
            let stack = NSStackView(views: [title, status, button])
            stack.orientation = .vertical
            stack.alignment = .centerX
            stack.spacing = 14
            stack.translatesAutoresizingMaskIntoConstraints = false
            recovery.addSubview(stack)
            NSLayoutConstraint.activate([
                stack.centerXAnchor.constraint(equalTo: recovery.centerXAnchor),
                stack.centerYAnchor.constraint(equalTo: recovery.centerYAnchor)
            ])
        }
        status.stringValue = message
        window.contentView = recovery
    }

    private func unavailable(_ error: Error) {
        if (error as NSError).code == NSURLErrorCancelled { return }
        retryTimer?.invalidate()
        if didTryStartup {
            showOffline("Could not reach the local server on port 8585.")
            return
        }
        didTryStartup = true
        showOffline("Starting the local Happex service…")
        let start = Process()
        start.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        start.arguments = ["kickstart", "gui/\(getuid())/com.happex.server"]
        do {
            try start.run()
        } catch {
            showOffline("Could not start the local service. Try again when it is running.")
            return
        }
        retryTimer = Timer.scheduledTimer(withTimeInterval: 2, repeats: false) { [weak self] _ in self?.reload() }
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        retryTimer?.invalidate()
        didTryStartup = false
        window.contentView = web
        if ProcessInfo.processInfo.arguments.contains("--verify") {
            webView.evaluateJavaScript("document.title + '|' + Boolean(document.getElementById('promptInput'))") { value, _ in
                if let value = value as? String {
                    print(value)
                }
                NSApp.terminate(nil)
            }
        }
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        unavailable(error)
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        unavailable(error)
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url = action.request.url else { decisionHandler(.cancel); return }
        if url.scheme == address.scheme && url.host == address.host && url.port == address.port {
            decisionHandler(action.shouldPerformDownload ? .download : .allow)
        } else {
            if action.navigationType == .linkActivated && ["https", "http"].contains(url.scheme ?? "") {
                NSWorkspace.shared.open(url)
            }
            decisionHandler(.cancel)
        }
    }

    func webView(_ webView: WKWebView, decidePolicyFor response: WKNavigationResponse,
                 decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void) {
        let disposition = (response.response as? HTTPURLResponse)?.value(forHTTPHeaderField: "Content-Disposition")
        decisionHandler(disposition?.hasPrefix("attachment") == true ? .download : .allow)
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) {
        download.delegate = self
    }

    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse,
                  suggestedFilename: String, completionHandler: @escaping (URL?) -> Void) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedFilename
        panel.beginSheetModal(for: window) { result in completionHandler(result == .OK ? panel.url : nil) }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

let app = NSApplication.shared
let delegate = HappexApp()
app.setActivationPolicy(.regular)
app.delegate = delegate
app.run()
