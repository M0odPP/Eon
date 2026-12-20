# Eon logo

The logo of Eon and the icons made from it, as SVG files.

| File | Use |
| :--- | :--- |
| [eon-mark.svg](eon-mark.svg) | Logo in the color of the surrounding text (`currentColor`) |
| [eon-mark-white.svg](eon-mark-white.svg) | Logo for dark backgrounds |
| [eon-mark-dark.svg](eon-mark-dark.svg) | Logo for light backgrounds |
| [eon-wordmark-dark.svg](eon-wordmark-dark.svg), [eon-wordmark-light.svg](eon-wordmark-light.svg) | Logo with the name, for the dark and the light theme |
| [eon-app-icon.svg](eon-app-icon.svg) | Icon of applications and of the VS Code extension |
| [eon-social-preview.svg](eon-social-preview.svg), [eon-social-preview.png](eon-social-preview.png) | Preview image of the repository, 1280×640 |

## Shape and colors

The logo is drawn on a 128×128 grid with two paths:

- Upper wing: `M 18 82 C 42 54 70 34 108 24 C 86 52 68 70 50 84 L 56 64 C 42 70 30 76 18 82 Z`
- Lower wing: `M 57 88 C 72 76 86 62 100 44 C 92 70 80 90 62 106 L 57 88 Z`

`libs/eon_ui/src/brand.eon` and `libs/eon_win/src/icon.eon` contain the same shape, so programs can draw it at any size without an image file.

| Color | Value |
| :--- | :--- |
| Logo on dark backgrounds | `#FFFFFF` |
| Logo on light backgrounds | `#0F172A` |
| Background of the application icon | `#111827` to `#090D16`, border `#334155` to `#1E293B` |
| Icon of `.hal.eon` files | `#F59E0B` in dark themes, `#D97706` in light themes |
