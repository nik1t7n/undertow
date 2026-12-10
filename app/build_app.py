#!/usr/bin/env python3
"""Build native macOS Undertow.app (SwiftUI + AppKit + ObjC++ undertow Metal engine, zero Xcode)."""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
APP_SRC = ROOT / "app"
BUILD = ROOT / "build"
APP_BUNDLE = BUILD / "Undertow.app"


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)


def write_info_plist(dst: Path):
    plist = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>Undertow</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>dev.undertow.app</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Undertow</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSAppTransportSecurity</key>
    <dict>
        <key>NSAllowsArbitraryLoads</key>
        <true/>
    </dict>
    <key>NSMicrophoneUsageDescription</key>
    <string>Undertow listens to your question in Voice mode and sends it to your own Mac for an answer.</string>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
</dict>
</plist>
"""
    dst.write_text(plist, encoding="utf-8")


def main():
    sdk = Path(subprocess.check_output(["xcrun", "--show-sdk-path", "--sdk", "macosx"], text=True).strip())
    clangxx = Path(subprocess.check_output(["xcrun", "--find", "clang++"], text=True).strip())
    swiftc = Path(subprocess.check_output(["xcrun", "--find", "swiftc"], text=True).strip())

    obj_dir = BUILD / "obj-mac"
    obj_dir.mkdir(parents=True, exist_ok=True)

    if APP_BUNDLE.exists():
        shutil.rmtree(APP_BUNDLE)
    macos_dir = APP_BUNDLE / "Contents/MacOS"
    res_dir = APP_BUNDLE / "Contents/Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compile ObjC++ undertow engine + bridge for arm64 macOS
    cxx_sources = [
        ROOT / "engine/q4mob_engine.mm",
        ROOT / "engine/q4mob_tokenizer.mm",
        ROOT / "engine/uloop_engine.mm",
        APP_SRC / "bridge/undertow_bridge.mm",
    ]
    cxx_objs = []
    for src in cxx_sources:
        obj = obj_dir / (src.stem + ".o")
        cxx_objs.append(obj)
        run([
            clangxx,
            "-arch", "arm64",
            "-mmacosx-version-min=14.0",
            "-isysroot", sdk,
            "-O3",
            "-std=c++17",
            "-fobjc-arc",
            "-I", ROOT / "engine",
            "-I", APP_SRC / "bridge",
            "-c", src,
            "-o", obj,
        ])

    # 2. Compile SwiftUI macOS app and link with engine objects
    swift_sources = sorted((APP_SRC / "Sources").glob("*.swift"))
    cmd = [
        swiftc,
        "-parse-as-library",
        "-swift-version", "6",
        "-O",
        "-sdk", sdk,
        "-target", "arm64-apple-macosx14.0",
        "-import-objc-header", APP_SRC / "bridge/undertow_bridge.h",
        "-module-name", "Undertow",
        "-o", macos_dir / "Undertow",
    ] + swift_sources + cxx_objs + [
        "-lc++",
        "-framework", "Foundation",
        "-framework", "Metal",
        "-framework", "AppKit",
        "-framework", "SwiftUI",
        "-framework", "Vision",
        "-framework", "CoreImage",
        "-framework", "AVFoundation",
    ]
    run(cmd)

    # 3. Build bare-metal undertow_dit helper and bundle Info.plist + Metal kernels + AppIcon
    run(["make", "out/undertow_dit"])
    write_info_plist(APP_BUNDLE / "Contents/Info.plist")
    shutil.copy2(ROOT / "engine/q4mob_kernels.metal", res_dir / "q4mob_kernels.metal")
    shutil.copy2(ROOT / "engine/udit_kernels.metal", res_dir / "udit_kernels.metal")
    shutil.copy2(ROOT / "engine/uloop_kernels.metal", res_dir / "uloop_kernels.metal")
    shutil.copy2(ROOT / "out/undertow_dit", res_dir / "undertow_dit")
    (res_dir / "undertow_dit").chmod(0o755)
    icon_src = APP_SRC / "Resources/AppIcon.icns"
    if icon_src.exists():
        shutil.copy2(icon_src, res_dir / "AppIcon.icns")
    run(["codesign", "--force", "--sign", "-", APP_BUNDLE])
    print(f"Built native macOS app: {APP_BUNDLE}", flush=True)

    if "--install" in sys.argv[1:]:
        dst = Path("/Applications/Undertow.app")
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(APP_BUNDLE, dst, symlinks=True)
        run(["codesign", "--force", "--sign", "-", dst])
        lsreg = "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
        if Path(lsreg).exists():
            subprocess.run([lsreg, "-f", str(dst)], check=False)
        print(f"Installed native macOS app: {dst}", flush=True)


if __name__ == "__main__":
    main()
