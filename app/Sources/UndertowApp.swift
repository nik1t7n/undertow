import AppKit
import SwiftUI

@main
struct UndertowApp: App {
    @StateObject private var vm = UndertowViewModel()

    init() {
        NSApplication.shared.setActivationPolicy(.regular)
    }

    var body: some Scene {
        WindowGroup("Undertow") {
            ContentView(vm: vm)
                .onAppear {
                    NSApp.activate(ignoringOtherApps: true)
                }
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1140, height: 760)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New") {
                    NotificationCenter.default.post(name: .utowNewItem, object: nil)
                }
                .keyboardShortcut("n", modifiers: .command)
            }

            CommandMenu("View") {
                Button(vm.sidebarOpen ? "Hide Sidebar" : "Show Sidebar") {
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                        vm.sidebarOpen.toggle()
                    }
                }
                .keyboardShortcut("s", modifiers: .command)

                Button(vm.inspectorOpen ? "Hide Inspector" : "Show Inspector") {
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                        vm.inspectorOpen.toggle()
                    }
                }
                .keyboardShortcut("i", modifiers: .command)

                Button("Search Chats") {
                    NotificationCenter.default.post(name: .utowFocusSearch, object: nil)
                }
                .keyboardShortcut("k", modifiers: .command)

                Divider()

                Button("Cycle Theme") {
                    vm.settings.theme = vm.settings.theme.next
                    vm.saveSettings()
                }
                .keyboardShortcut("l", modifiers: [.command, .shift])
            }
        }
    }
}
