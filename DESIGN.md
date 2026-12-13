---
design_system: "Gemini Soft Sky-Blue Glow (VoltAgent/awesome-design-md)"
theme_mode: "light-first-showcase"
colors:
  canvas: "#F8FAFD"
  surface: "#FFFFFF"
  surface_tint: "#EEF4FF"
  surface_sky: "#E8F0FE"
  surface_mint: "#ECFDF5"
  surface_coral: "#FEF2F2"
  surface_amber: "#FFFBEB"
  accent_primary: "#1A73E8"
  accent_sky: "#4285F4"
  accent_teal: "#0D9488"
  accent_coral: "#D93025"
  accent_amber: "#D97706"
  ink_primary: "#1F2937"
  ink_secondary: "#5F6368"
  ink_muted: "#80868B"
  border_hairline: "#DCE5F5"
typography:
  display_cjk: "Microsoft YaHei"
  body_cjk: "Microsoft YaHei"
  mono: "Consolas"
  slide_title_pt: 26
  card_title_pt: 16
  body_pt: 14
  kpi_pt: 32
radius:
  card_adjust: 0.08
  pill_adjust: 0.45
spacing:
  slide_margin_in: 0.65
  card_gap_in: 0.30
elevation:
  style: "soft-tinted-surfaces-with-hairline-borders"
---

# DESIGN.md — ScopeRF-RAG Visual Design System

## 1. Overview / Visual Theme & Atmosphere
- **Reference System**: `Gemini` from `VoltAgent/awesome-design-md` — airy off-white canvas (`#F8FAFD`), soft sky-blue ambient glow (`#E8F0FE` / `#EEF4FF`), generous pill capsules, and friendly high-legibility typography tailored for non-NLP general audiences.
- **Density Mandate**: Showcase-first, low information density. Every 16:9 slide communicates **one core story**, leaving at least **35%–45% open breathing whitespace**.

## 2. Color Palette & Semantic Roles
| Role | Hex | Usage |
| :--- | :--- | :--- |
| Canvas | `#F8FAFD` | Primary light slide backdrop |
| Elevated Card | `#FFFFFF` | Main content cards with `#DCE5F5` hairline border |
| Soft Sky Glow | `#E8F0FE` / `#EEF4FF` | Hero badges, proposed method highlights, soft ambient circles |
| Gemini Blue | `#1A73E8` | Primary brand accent, arrows, key takeaways, "Ours" chart bars |
| Mint / Teal Safe | `#0D9488` / `#ECFDF5` | Verified wins, Scope-Safe guarantees, rescued cases |
| Coral Alert | `#D93025` / `#FEF2F2` | Failure examples ("Silent Scope-Breaking"), honest negative boundary |
| Ink Hierarchy | `#1F2937` / `#5F6368` / `#80868B` | Headlines / body prose / subtle captions & footers |

## 3. Typography Rules
- **Font Family**: `Microsoft YaHei` for crisp CJK/Latin legibility on Windows & PowerPoint; `Consolas` with tabular alignment for numbers and short tags.
- **Scale Hierarchy**: Cover Title `40–44 pt`, Slide Headline `24–26 pt Bold`, Card Heading `15.5–17 pt Bold`, Body Copy `13.5–15 pt` (never below `11.5 pt`), KPI Hero Numbers `30–34 pt Bold`.

## 4. Component Stylings
- **Pills & Badges**: Rounded capsules (`adjustments[0] = 0.45`) filled with `#E8F0FE` and `#1A73E8` bold text for section tags and quick takeaways.
- **Cards**: Softly rounded rectangles (`adjustments[0] = 0.08`), `#FFFFFF` fill, `1 pt` `#DCE5F5` hairline outline, generous inner padding (`0.22–0.28 in`).
- **Diagrams**: Native vector shapes (document cards, scissors/lock indicators, directional flow arrows) instead of dense text paragraphs.

## 5. Layout Principles
- 16:9 widescreen (`13.333 in × 7.5 in`), consistent `0.65 in` left/right margins.
- Max 2–3 visual zones per slide; max 3 short bullets per card (≤ 22–26 Chinese characters per bullet line).
- Every slide headline is a plain-language takeaway sentence understandable without NLP background.

## 6. Depth, Elevation & Performance Budget
- Subtle layered atmospheric glow circles (`#E8F0FE` / `#DBEAFE`) placed behind hero zones (no heavy raster shadows or slow blur filters in PPTX).
- High-DPI (`240 dpi`) transparent-background Matplotlib charts strictly inheriting the exact hex tokens above.

## 7. Do's and Don'ts
- **DO**: Use everyday analogies (juice blender, index cards, glue & doors, steel wire) and concrete contract snippets.
- **DON'T**: Dump raw LaTeX equations, unexplained NLP acronyms (`Pk`, `WD`, `MRR`, `NDCG`, `SLM`, `NLI` without plain glosses), or dense academic tables onto showcase slides.

## 8. Responsive & Print Behavior
- Slide layout maintains safe `0.45 in` bottom footer clearance and exports cleanly to 16:9 PDF/PNG via LibreOffice or PowerPoint without text clipping.

## 9. Agent Prompt Guide
- PPTX and Matplotlib generators (`scripts/build_mechanism_ppt.py`) MUST consume the exact hex tokens declared in the YAML frontmatter above (`#F8FAFD`, `#1A73E8`, `#4285F4`, `#0D9488`, `#D93025`, `#1F2937`, `#5F6368`, `#DCE5F5`).
