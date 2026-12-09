#!/usr/bin/env bash
# Rebase this fork's master onto upstream (pop-os/cosmic-comp), rebuild,
# install to ~/.local/bin, and push the rebased master to origin.
# Does nothing when upstream has no new commits.
#
#   scripts/update-from-upstream.sh            update if upstream moved
#   scripts/update-from-upstream.sh --force    rebuild and install even if not
#   scripts/update-from-upstream.sh --no-push  leave origin/master alone
set -euo pipefail

# Everything runs from main(): the rebase may rewrite this very file, and bash
# reads scripts lazily, so the whole body must be parsed before git touches it.
main() {
    local force=0 push=1
    for a in "$@"; do
        case $a in
            --force) force=1 ;;
            --no-push) push=0 ;;
            *) die "usage: $0 [--force] [--no-push]" ;;
        esac
    done

    local repo dst
    repo=$(cd "$(dirname "$0")/.." && pwd)
    dst="$HOME/.local/bin/cosmic-comp"
    cd "$repo"

    [[ $(git symbolic-ref --short HEAD) == master ]] || die "not on master"
    git diff --quiet HEAD && [[ -z $(git status --porcelain --untracked-files=no) ]] \
        || die "working tree is dirty"

    say "Fetching upstream and origin"
    git fetch --quiet upstream master
    git fetch --quiet origin master

    local origin_sha
    origin_sha=$(git rev-parse origin/master)
    if [[ $(git rev-parse HEAD) != "$origin_sha" ]]; then
        # A finished rebase whose push never happened (--no-push, blocked push)
        # leaves origin with nothing master lacks; anything else is a real divergence.
        local missing
        missing=$(git cherry HEAD "$origin_sha")
        [[ $missing != *+* ]] \
            || die "origin/master ($(git rev-parse --short "$origin_sha")) has commits master ($(git rev-parse --short HEAD)) lacks; sort that out first"
        say "origin/master ($(git rev-parse --short "$origin_sha")) holds nothing master lacks; master will be pushed over it"
    fi

    local new build=1
    new=$(git rev-list --count HEAD..upstream/master)
    if ((new == 0)); then
        say "Upstream has nothing new (upstream/master $(git rev-parse --short upstream/master))."
        if ((!force)) && [[ $("$dst" --version 2>/dev/null) == *"$(git rev-parse HEAD)"* ]]; then
            say "Installed binary already matches master."
            build=0
        else
            ((force)) || say "Installed binary doesn't match master; rebuilding."
        fi
    else
        say "Upstream has $new new commit(s):"
        git log --oneline HEAD..upstream/master | sed 's/^/    /'

        local backup="backup/pre-rebase-$(date +%F-%H%M)"
        git branch "$backup"
        say "Backed up master as $backup; rebasing onto upstream/master"
        if ! git rebase upstream/master; then
            git rebase --abort
            die "rebase conflicted; aborted, master untouched. Resolve by hand: git rebase upstream/master"
        fi
    fi

    if ((build)); then
        say "Building (release)"
        cargo build --release

        if [[ -e $dst ]]; then
            # The running compositor is the last known-good build: keep it for rollback.
            cp -p "$dst" "$dst.prev"
        fi
        install -m0755 target/release/cosmic-comp "$dst.new"
        mv -f "$dst.new" "$dst" # rename, so the running compositor keeps its old inode
        say "Installed $("$dst" --version)"
    fi

    if ((push)) && [[ $(git rev-parse HEAD) != "$origin_sha" ]]; then
        say "Pushing rebased master to origin"
        git push --force-with-lease=master:"$origin_sha" origin master
    fi

    ((build)) || return 0
    cat <<EOF

Log out and back in to run the new build.
Roll back: mv ~/.local/bin/cosmic-comp.prev ~/.local/bin/cosmic-comp, then log out and in.
EOF
    local stale
    stale=$(git for-each-ref --format='%(refname:short)' 'refs/heads/backup/' | paste -sd' ')
    [[ -z $stale ]] || say "Backup branches you may delete once this build proves itself: $stale"
}

say() { printf '\033[1m==>\033[0m %s\n' "$*"; }
die() { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }

main "$@"
exit
