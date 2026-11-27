---
name: Linear High-Density Terminal
colors:
  surface: '#0f131c'
  surface-dim: '#0f131c'
  surface-bright: '#353943'
  surface-container-lowest: '#0a0e17'
  surface-container-low: '#181b25'
  surface-container: '#1c1f29'
  surface-container-high: '#262a34'
  surface-container-highest: '#31353f'
  on-surface: '#dfe2ef'
  on-surface-variant: '#c7c4d7'
  inverse-surface: '#dfe2ef'
  inverse-on-surface: '#2c303a'
  outline: '#908fa0'
  outline-variant: '#464554'
  surface-tint: '#c0c1ff'
  primary: '#c0c1ff'
  on-primary: '#1000a9'
  primary-container: '#8083ff'
  on-primary-container: '#0d0096'
  inverse-primary: '#494bd6'
  secondary: '#7bd0ff'
  on-secondary: '#00354a'
  secondary-container: '#00a6e0'
  on-secondary-container: '#00374d'
  tertiary: '#4edea3'
  on-tertiary: '#003824'
  tertiary-container: '#00885d'
  on-tertiary-container: '#000703'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#e1e0ff'
  primary-fixed-dim: '#c0c1ff'
  on-primary-fixed: '#07006c'
  on-primary-fixed-variant: '#2f2ebe'
  secondary-fixed: '#c4e7ff'
  secondary-fixed-dim: '#7bd0ff'
  on-secondary-fixed: '#001e2c'
  on-secondary-fixed-variant: '#004c69'
  tertiary-fixed: '#6ffbbe'
  tertiary-fixed-dim: '#4edea3'
  on-tertiary-fixed: '#002113'
  on-tertiary-fixed-variant: '#005236'
  background: '#0f131c'
  on-background: '#dfe2ef'
  surface-variant: '#31353f'
typography:
  headline-xl:
    fontFamily: Inter
    fontSize: 2.25rem
    fontWeight: '600'
    lineHeight: 2.75rem
    letterSpacing: -0.025em
  headline-lg:
    fontFamily: Inter
    fontSize: 1.75rem
    fontWeight: '600'
    lineHeight: 2.25rem
    letterSpacing: -0.02em
  headline-lg-mobile:
    fontFamily: Inter
    fontSize: 1.375rem
    fontWeight: '600'
    lineHeight: 1.75rem
    letterSpacing: -0.015em
  headline-md:
    fontFamily: Inter
    fontSize: 1.25rem
    fontWeight: '500'
    lineHeight: 1.75rem
    letterSpacing: -0.015em
  body-lg:
    fontFamily: JetBrains Mono
    fontSize: 0.9375rem
    fontWeight: '400'
    lineHeight: 1.5rem
  body-md:
    fontFamily: JetBrains Mono
    fontSize: 0.8125rem
    fontWeight: '400'
    lineHeight: 1.25rem
  body-sm:
    fontFamily: JetBrains Mono
    fontSize: 0.75rem
    fontWeight: '400'
    lineHeight: 1.125rem
  label-md:
    fontFamily: JetBrains Mono
    fontSize: 0.8125rem
    fontWeight: '500'
    lineHeight: 1.25rem
    letterSpacing: 0.01em
  label-sm:
    fontFamily: JetBrains Mono
    fontSize: 0.6875rem
    fontWeight: '500'
    lineHeight: 1rem
    letterSpacing: 0.02em
  label-xs:
    fontFamily: JetBrains Mono
    fontSize: 0.625rem
    fontWeight: '500'
    lineHeight: 0.875rem
    letterSpacing: 0.04em
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  gutter: 1rem
  gutter-compact: 0.5rem
  margin: 1.5rem
  margin-mobile: 1rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 0.75rem
  space-lg: 1.25rem
  space-xl: 2rem
---

## Brand & Style

This design system delivers an ultra-precise, high-density developer console environment tailored for machine intelligence, telemetry, and customer sentiment analytics. It projects surgical speed, deterministic outcomes, and extreme operational clarity. 

The aesthetic is anchored in:
- **Developer Utilitarianism:** High information density without visual clutter, prioritizing data scanability and keyboard-driven efficiency.
- **Electric Accent Calibration:** Deep obsidian foundation contrasted with focused bursts of electric indigo and cyan to draw immediate visual focus to active states, critical insights, and telemetry signals.
- **Architectural Edge Discipline:** Hairline structural dividers, subtle inner glow states, and crisp geometric precision inspired by professional code environments.

## Colors

The palette establishes an ultra-low-luminance canvas that minimizes eye fatigue during extended deep-work sessions while maintaining WCAG AAA contrast for analytical telemetry.

### Palette Architecture
- **Canvas Base (`#090D16` / `#0B0F19`):** Ground level obsidian slate. Used for master screen backdrops and canvas containers.
- **Surfaces:**
  - `surface-dim`: `#0B0F19` (Canvas baseline)
  - `surface`: `#0F172A` (Sidebar panels, table sheets)
  - `surface-container`: `#1E293B` (Cards, inactive inputs, modal bodies)
  - `surface-container-high`: `#243047` (Hover states, nested code blocks, table headers)
  - `surface-container-highest`: `#334155` (Active selection items, badge fills, popover chrome)
- **Dividers & Strokes:** Hairline borders are strictly `#1E293B` for quiet divisions, elevating to `#334155` for high-focus boundaries and active cards.
- **Typography:**
  - `text-primary`: `#F8FAFC` (Titles, scalar readings, dynamic metrics)
  - `text-secondary`: `#94A3B8` (Metadata labels, schema paths, axis units)
  - `text-muted`: `#64748B` (Inactive states, hotkey hints, table line numbers)
- **Semantic Accents:**
  - `primary`: `#6366F1` (Electric Indigo — primary commands, focused selections)
  - `secondary`: `#38BDF8` (Cyan — stream endpoints, secondary highlights, informational tags)
  - `positive`: `#10B981` (Emerald — positive sentiment, uptime, healthy latency)
  - `neutral`: `#64748B` / `#94A3B8` (Slate — neutral sentiment, baseline indicators)
  - `negative`: `#F43F5E` (Rose/Crimson — negative sentiment, ingestion spikes, error logs)

## Typography

The type system merges structural clarity with rigorous technical alignment:
- **Headlines (`Inter`):** Tightly tracked, semi-bold sans-serif for high-level module titles, metric values, and dashboard views. Clean, modern, and unobtrusive.
- **Body & Telemetry (`JetBrains Mono`):** Fixed-width clarity across all analytical data, log streams, sentiment scores, model weights, and status counters. Tabular numbers prevent shifting layouts during real-time streaming updates.
- **Scale Usage:**
  - High-level KPIs utilize `headline-xl` (Inter) for the numerical value, combined with `label-sm` (JetBrains Mono) for metric definition.
  - Review feed analysis and conversational intelligence tokens use `body-md` for high reading speed across dense text.
  - Monospaced labels are kept uppercase or camelCase when displaying machine attributes (`MODEL_V3.2`, `latencyMs`, `SENTIMENT_DELTA`).

## Layout & Spacing

The layout model emphasizes high-density situational awareness, using a 12-column adaptive fluid grid engineered for multi-pane developer workflows.

### Grid & Layout Rules
- **Desktop (>= 1280px):** 12-column grid, 16px (`gutter`) gutters, and 24px (`margin`) outer edge margins. Collapsible utility sidebars (240px fixed width) dock cleanly to persistent 48px command rails.
- **Tablet (768px - 1279px):** 6-column grid with 16px gutters; non-essential telemetry drawers collapse into overlay panels triggered by global keyboard hotkeys (`⌘+K` / `⌘+J`).
- **Mobile (< 768px):** Single-column stacked stream, 8px gutters, 16px outer margin. Interactive data views switch to scrollable cards with fixed inline metrics.

### Component Spacing Rhythm
- Density is maintained via 4px baseline increments. Vertical paddings in lists and table rows are tightly bound to 6px (`0.375rem`) or 8px (`space-sm`) to maximize visible records above the fold.
- Component groupings (e.g., metric label + value + sparkline) use `space-xs` (4px) to preserve cognitive grouping.

## Elevation & Depth

Visual hierarchy is constructed through luminous edge diffraction and tonal stacking rather than heavy, blurred shadows.

### The Depth Architecture
- **Layer 0 (Canvas):** Base background `#090D16`. Flat, non-reflective.
- **Layer 1 (Card & Module Deck):** `#0F172A` background encased in a 1px solid stroke of `#1E293B`.
- **Layer 2 (Overlays, Floating Toolbars, Menus):** `#1E293B` background with subtle backdrop-blur (12px to 16px) at 85% opacity, framed by a 1px stroke of `#334155`.
- **Layer 3 (Modals & Command Palettes):** Dark glassmorphic layer (`#111827` at 90% opacity with 20px blur), an outer hairline border of `#334155`, and a 1px inner ambient rim glow (`inset 0 1px 0 0 rgba(255, 255, 255, 0.08)`).

### Hairline Borders & Edge Highlights
- Shadows are minimal, directional, and tinted: `0 8px 32px -4px rgba(0, 0, 0, 0.6)`.
- Cards under active or focused states receive a localized electric indigo boundary glow: `0 0 0 1px #6366F1, 0 0 16px -2px rgba(99, 102, 241, 0.25)`.

## Shapes

The design system adopts a calibrated soft geometry (`roundedness: 1`), balancing technical exactness with contemporary product polish.

- **Standard Elements (0.25rem / 4px):** Inputs, metric badges, telemetry tags, table selections, and keyboard shortcut chips (`kbd`).
- **Mid-level Containers (0.5rem / 8px):** Primary analytical cards, terminal output logs, slide-over panels, and data table wrappers.
- **Complex Floating Chromes (0.75rem / 12px):** Command palettes, modal windows, and dialog overlays.
- **Status Dots & Pill Badges:** Micro-indicator rings and status pips retain full spherical geometry (`9999px`) to create strong shape contrast against rectilinear modules.

## Components

### Buttons
- **Primary:** Background `#6366F1`, text `#FFFFFF`, 1px border `transparent`, subtle inset top glow `inset 0 1px 0 0 rgba(255, 255, 255, 0.2)`. Hover shifts to `#4F46E5` with an indigo aura.
- **Secondary:** Background `#1E293B`, text `#F8FAFC`, 1px border `#334155`. Hover transitions to background `#243047` and border `#64748B`.
- **Ghost / Terminal:** Transparent background, text `#94A3B8`, hover background `#1E293B`, text `#F8FAFC`. Accompanied by monospaced keyboard accelerator hints on the right.

### Input Fields & Search Bars
- Background `#0F172A`, 1px border `#1E293B`, font `JetBrains Mono` (`body-md`), text `#F8FAFC`, placeholder `#64748B`.
- Focused state: 1px border `#6366F1`, inner shadow `0 0 0 1px #6366F1`, accompanied by an electric indigo caret.
- Integrated quick-action tags (e.g., `filter:sentiment=negative`) render as inline micro-chips (`#1E293B` background, `#38BDF8` text).

### Sentiment Badges & Status Chips
- Height: 20px, font `JetBrains Mono` (`label-xs`), uppercase with tracking `0.04em`.
- **Positive:** Border and text `#10B981`, background `rgba(16, 185, 129, 0.08)`. Features an active 4px radial telemetry dot.
- **Neutral:** Border and text `#94A3B8`, background `rgba(148, 163, 184, 0.08)`.
- **Negative:** Border and text `#F43F5E`, background `rgba(244, 63, 94, 0.10)`.

### Cards & Data Panels
- Background `#0F172A`, 1px hairline border `#1E293B`, padding `1rem` to `1.25rem`.
- Header row contains mono metadata, timestamp, and optional status pip.
- Inner data sections use a 1px border divider `#1E293B` with 0 margins to form multi-cell developer grids.

### Tables & Review Intelligence Logs
- Alternating row interaction: Baseline `#0F172A`, hover `#1E293B`, active selection highlighted with a 2px left border in `#6366F1`.
- Numeric cells right-align with fixed tabular figures. Sentiment scores render alongside mini inline distribution bars (`#10B981` positive, `#F43F5E` negative).

### Telemetry Status Dots
- 6px circular indicators embedded across cluster nodes and engine monitors.
- Operational: Static `#10B981` with an outer concentric ping ring (`rgba(16, 185, 129, 0.4)`).
- Processing: Static `#38BDF8` with a rhythmic breath animation.
- Incident/Degraded: `#F43F5E` with steady high-contrast visibility.