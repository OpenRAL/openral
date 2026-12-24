# Real Grocery Shop assets: source and licence

These files are **not** under this repository's Apache-2.0 licence.

| | |
|---|---|
| Work | the 3D store of the OpenAMRobot roadmap page |
| Source | <https://docs.openamrobot.ai/assets/roadmap/robot.html> (`docs/assets/roadmap/robot.html` in [`openAMRobot/openamrobot-docs`](https://github.com/openAMRobot/openamrobot-docs)), exported in December 2026 |
| Author | Copyright © 2021-2026 OpenAMRobot (Botshare LTD) |
| Licence | [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0). The page states: "Licence: content CC-BY-4.0, software MIT, hardware CERN-OHL-P-2.0." |
| Not licensed | the OpenAMRobot name and logos; a sign texture shows the name |

The page makes no separate statement about the 3D store. The source repository's
`LICENSING.md` says the licence of simulation assets is "stated per asset after individual
review".

Nothing here means that OpenAMRobot endorses OpenRAL or this scene.

## What OpenRAL changed

`tools/export_real_grocery_shop.py` made these files from the page running in a browser:

- `meshes/`: the store's shapes as OBJ files, the fixed ones merged per material; a hull
  file per product variant holds all its parts; identical files are stored once.
- `textures/`: the page's label, sign and tile images as PNG files, unchanged. A few signs
  are cut off at the edges, as on the page.
- `store.json`: materials and placements, plus collision boxes that the page does not have.
- `plan.json`: shelf sizes, planograms and the product catalogue from the page's source.
- `layout.json`: the products OpenRAL keeps (570 of 2,246), spaced 10 cm apart where the
  robot can pick them.
- `swaps.json`: product groups whose product OpenRAL replaced by another of the page's, so
  the robot can reach each kind (`tools/real_grocery_shop_swaps.py`).
