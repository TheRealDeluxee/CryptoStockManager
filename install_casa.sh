#!/bin/bash
# CaSa setup for Mac and Linux. In a terminal:  bash install_casa.sh
# It loads a Python of its own for CaSa into ~/.local/share/casa (no administrator rights; a Python of your system is neither used nor
# changed) and starts the same setup wizard as on Windows: that loads the newest CaSa release from GitHub, installs the Python packages,
# asks for your Telegram bot and API keys and writes the start file.
# Started again: change the settings or update CaSa; your own files stay. Raspberry Pi with the CaSa image: casa-setup, casa-update.
# The wizard is the Python part of install_casa.bat, so there is only one; it is loaded from GitHub at every start.
WIZARD_URL="https://raw.githubusercontent.com/GreenKnobit/CaSa/main/install_casa.bat"

# The Python: a fixed file of https://github.com/astral-sh/python-build-standalone, taken only when its SHA-256 is the one below.
# A new one: change version, date and the checksums here and in install_casa.bat (tests/test_installer.py compares them).
PYTHON_VERSION=3.13.18
PYTHON_DATE=20261215
SHA_MAC_ARM=d48c41b0e03bb060c3a87e18b00e4b1947671fb0286fa6c9066e1637f40c82c8
SHA_MAC_INTEL=f42a1c210e73a27dcbecb5bafc0ef6733b5d9f2606c73fc714ecef3e3428cfc0
SHA_LINUX_INTEL=ff74eb4cbfedf13968cb04545b4626bbcd1c05bf976f7dbaa625cb5143ef44b7
SHA_LINUX_ARM=6ba18019c976442543df14609e3c8d32943a85dff417900cea3fc9290a61748d

stop() {
    printf '\n%s\n' "$@"
    exit 1
}

load() {   # address, file
    if command -v curl >/dev/null; then
        curl -fsSL --retry 3 --connect-timeout 30 -o "$2" "$1"
    elif command -v wget >/dev/null; then
        wget -q --tries=3 --timeout=30 -O "$2" "$1"
    else
        stop "The program curl is missing. Install it (e.g.  sudo apt install curl ) and start this setup again."
    fi
}

checksum() {
    if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d ' ' -f 1
}

choose_python() {   # TARGET and SHA for this computer
    local again="Other ways to run CaSa: https://github.com/GreenKnobit/CaSa/blob/main/docs/installation.md"
    case "$(uname -s) $(uname -m)" in
        "Darwin arm64") TARGET=aarch64-apple-darwin SHA=$SHA_MAC_ARM ;;
        "Darwin x86_64") TARGET=x86_64-apple-darwin SHA=$SHA_MAC_INTEL ;;
        "Linux x86_64") TARGET=x86_64-unknown-linux-gnu SHA=$SHA_LINUX_INTEL ;;
        "Linux aarch64" | "Linux arm64") TARGET=aarch64-unknown-linux-gnu SHA=$SHA_LINUX_ARM ;;
        *) stop "CaSa needs a 64-bit system on an Intel, AMD or ARM processor. This one is: $(uname -s) $(uname -m)." "$again" ;;
    esac
    [ "$(uname -s)" = Linux ] || return 0
    # Raspberry Pi OS 32-bit runs on a 64-bit kernel: uname alone would say aarch64
    [ "$(getconf LONG_BIT)" = 64 ] || stop "This system has 32 bit. CaSa needs a 64-bit one, on a Raspberry Pi: Raspberry Pi OS (64-bit) or the CaSa image." "$again"
    local libc
    libc=$(getconf GNU_LIBC_VERSION 2>/dev/null | sed -n 's/^glibc 2\.\([0-9]*\).*/\1/p')
    [ -n "$libc" ] && [ "$libc" -ge 28 ] || stop "This Linux is too old for the packages of CaSa, or of a kind they do not support (needed: glibc 2.28 or newer)." "$again"
}

own_python() {   # PY = the Python of CaSa, loaded when it is not there yet
    local base="${XDG_DATA_HOME:-$HOME/.local/share}/casa" name="python-$PYTHON_VERSION-$PYTHON_DATE"
    PY="$base/$name/bin/python3"
    "$PY" -c 'import ssl, venv' 2>/dev/null && return 0
    echo "Loading Python $PYTHON_VERSION for CaSa (about 30 MB) ..."
    mkdir -p "$base" && WORK=$(mktemp -d "$base/loading.XXXXXX") || stop "The folder $base could not be written."
    load "https://github.com/astral-sh/python-build-standalone/releases/download/$PYTHON_DATE/cpython-$PYTHON_VERSION%2B$PYTHON_DATE-$TARGET-install_only_stripped.tar.gz" "$WORK/python.tar.gz" \
        || stop "Python could not be loaded from GitHub. Please check the internet connection and start this setup again."
    [ "$(checksum "$WORK/python.tar.gz")" = "$SHA" ] \
        || stop "The loaded file is damaged or not the expected one (its checksum is wrong). Nothing was installed. Please start this setup again."
    tar -xzf "$WORK/python.tar.gz" -C "$WORK" && "$WORK/python/bin/python3" -c 'import ssl, venv' \
        || stop "The loaded Python does not run on this computer. Nothing was installed." "Free space on the disk is needed too: about 1 GB."
    rm -rf "${base:?}/$name"          # an incomplete one
    mv "$WORK/python" "$base/$name" || stop "Python could not be saved in $base."
}

certificates() {   # where this system keeps the certificates of the internet: the loaded Python cannot know it
    [ -n "$SSL_CERT_FILE" ] && return 0
    local file
    for file in /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/ca-bundle.pem /etc/ssl/cert.pem; do
        if [ -f "$file" ]; then
            export SSL_CERT_FILE="$file"
            return 0
        fi
    done
}

# everything in a function that ends with exit: bash knows it as a whole, so an update may replace this file meanwhile
main() {
    local here code
    [ -f /etc/casa-image ] && stop "This is the CaSa image for the Raspberry Pi. Use  casa-setup  (settings) or  casa-update  (new version)."
    [ -t 0 ] || stop "The setup asks questions: save this file and start it in a terminal with  bash install_casa.sh"
    [ "$(id -u)" = 0 ] && [ -n "$SUDO_USER" ] && stop "Please start it without sudo: CaSa needs no administrator rights."
    here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || exit 1
    WORK=""
    trap '[ -n "$WORK" ] && rm -rf "$WORK"' EXIT
    choose_python
    own_python
    certificates
    [ -n "$WORK" ] || WORK=$(mktemp -d "${TMPDIR:-/tmp}/casa_setup.XXXXXX") || exit 1
    # without internet the one of the CaSa folder: enough to change the settings
    load "$WIZARD_URL" "$WORK/wizard.bat" || cp "$here/install_casa.bat" "$WORK/wizard.bat" 2>/dev/null \
        || stop "The setup could not be loaded from GitHub. Please check the internet connection and start it again."
    tr -d '\r' <"$WORK/wizard.bat" | sed '1,/^:: ==PYTHON==$/d' >"$WORK/wizard.py"
    # an older one (the CaSa folder of a version before this script) knows only Windows
    grep -q '^START_SH = ' "$WORK/wizard.py" || stop "The setup could not be loaded completely. Please check the internet connection and start it again."
    "$PY" "$WORK/wizard.py" "$here" "$here/$(basename "${BASH_SOURCE[0]}")"
    code=$?
    exit $code
}

main "$@"
