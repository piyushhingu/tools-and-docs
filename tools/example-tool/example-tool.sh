#!/bin/bash
# Example Tool - A simple demonstration tool

set -euo pipefail

show_help() {
    cat << EOF
Example Tool

Usage: $(basename "$0") [OPTIONS]

Options:
    -h, --help      Show this help message
    -v, --version   Show version
    -n, --name      Name to greet

Example:
    $(basename "$0") --name "World"
EOF
}

main() {
    local name="World"

    while [[ $# -gt 0 ]]; do
        case $1 in
            -h|--help)
                show_help
                exit 0
                ;;
            -v|--version)
                echo "example-tool v1.0.0"
                exit 0
                ;;
            -n|--name)
                name="$2"
                shift 2
                ;;
            *)
                echo "Unknown option: $1"
                show_help
                exit 1
                ;;
        esac
    done

    echo "Hello, $name!"
}

main "$@"