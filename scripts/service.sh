#!/usr/bin/env bash
# Shared by the installer and installed launcher. Callers set prefix and define die.
nano_paths() {
    [[ -n ${prefix:-} && $prefix != / && $prefix != *$'\n'* ]] || die 'Invalid installation prefix'
    cli=$prefix/bin/nosia-nano
    dest=$prefix/lib/nosia-nano
    link=../lib/nosia-nano/nosia-nano
}

nano_check_prefix() {
    if [[ -e $cli || -L $cli ]]; then
        [[ -L $cli && $(readlink "$cli") == "$link" ]] || die "Unrelated command: $cli"
    fi
    if [[ -e $dest || -L $dest ]]; then
        [[ ! -L $dest && -f $dest/.nosia-install ]] || die "Unmanaged installation: $dest"
        # Never discard user data that was added to the installation directory.
        (
            shopt -s dotglob nullglob
            for file in "$dest"/*; do
                [[ -f $file && ! -L $file ]] || die "Unexpected entry: $file"
                case ${file##*/} in
                    .nosia-install|engine|nosia-nano|host.sh|service.sh|profile|sessions|model.sha256|model-dir|cuda-dir|LICENSE|NOTICE|MODEL-LICENSE.md|THIRD_PARTY_NOTICES.md|COPYRIGHT-library.html) ;;
                    *) die "Unmanaged file: $file" ;;
                esac
            done
        )
    fi
}

nano_remove() {
    [[ -f $dest/.nosia-install ]] || die "No installation under $prefix"
    if [[ -L $cli ]]; then rm -- "$cli"; fi
    rm -rf -- "$dest"
    echo "Removed Nosia Nano from $prefix. Cached models were kept."
}
