# Eon for VS Code

Support for Eon in VS Code, Cursor and VSCodium:

- syntax highlighting,
- errors while you type, completion, go to definition and formatting,
- types, effects, stack use and proven value ranges when you hover over a name,
- file icons, with a separate color for `.hal.eon` files.

## Installation

Run this in the root of the repository and restart the editor:

```bash
ln -s "$(pwd)/editors/vscode" ~/.vscode/extensions/eon-lang
```

For the icons of all Eon files, choose **Eon Wing File Icons** as the file icon theme.

The extension starts `selfhost/out/eonc2_rel` if the open folder contains it, and the `eon` command otherwise. Set `eon.compilerPath` to use another compiler.
