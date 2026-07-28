# TicTacToe AI — Android Port

A small Android app that loads the weights of the PyTorch-trained
`TicTacNet` (9 → 32 → 9) and runs inference by hand in Kotlin — no
TensorFlow Lite / ONNX / PyTorch Mobile dependency needed, since the
network is tiny (a couple of 9x32 and 32x9 matrix multiplies).

## What's in this folder

```
TicTacToeAI/
  app/src/main/
    java/com/example/tictactoeai/MainActivity.kt   <- UI + forward pass + game logic
    res/layout/activity_main.xml                    <- 3x3 board UI
    res/values/strings.xml
    AndroidManifest.xml
    assets/weights.json                              <- PLACEHOLDER (all zeros) — replace this!
  export_script/export_weights.py                    <- run this against your trained model
```

## Step 1 — Create a new project in Android Studio

Don't try to open this folder directly as a project — it's missing the
Gradle wrapper files that Android Studio generates automatically. Instead:

1. Android Studio → **New Project** → **Empty Views Activity** (NOT Compose)
2. Name: `TicTacToeAI`
3. Package name: `com.example.tictactoeai` (must match exactly, or update
   the `package` line at the top of `MainActivity.kt`)
4. Language: **Kotlin**
5. Minimum SDK: **API 24** (or lower — this app has no special requirements)
6. Finish, and let Gradle sync once with the default generated files.

## Step 2 — Replace/add the files from this folder

Copy these files from this download into the newly created project,
overwriting the wizard's defaults:

| From this folder | Goes to (inside your new project) |
|---|---|
| `app/src/main/java/com/example/tictactoeai/MainActivity.kt` | overwrite the existing `MainActivity.kt` |
| `app/src/main/res/layout/activity_main.xml` | overwrite the existing `activity_main.xml` |
| `app/src/main/res/values/strings.xml` | merge/overwrite the existing `strings.xml` |
| `app/src/main/AndroidManifest.xml` | overwrite the existing manifest |
| `app/src/main/assets/weights.json` | **new folder** — create `assets` under `app/src/main/` if it doesn't exist, and place this file inside |

Tip: in Android Studio's Project view, switch from "Android" view to
"Project" view (dropdown at top-left of the panel) to see the raw file
tree and make it easy to drag files into exactly the right folder,
including creating the `assets` folder.

## Step 3 — Export your real trained weights

The `weights.json` included here is a placeholder (all zeros) — it lets
the app compile and run immediately, but the AI will play nonsense moves
until you export the real weights.

1. Copy `export_script/export_weights.py` into the same folder as your
   PyTorch training script (or paste the `TicTacNet` class into it — it's
   already included, but must match your training script's architecture
   exactly, in particular `hidden_size`).
2. Make sure `large_model.pth` (from `torch.save(model.state_dict(), ...)`)
   is in that same folder.
3. Run:
   ```
   python export_weights.py
   ```
4. This produces a new `weights.json`. Copy it into
   `app/src/main/assets/weights.json` in your Android project,
   overwriting the placeholder.
5. Rebuild and rerun the app in Android Studio.

## Step 4 — Build and run

- Click the green **Run** button in Android Studio, targeting either an
  emulator or a physical device connected via USB debugging.
- No extra Gradle dependencies are required — the app uses `org.json`,
  which ships as part of the Android platform, so nothing needs adding
  to `app/build.gradle`.

## How it works

- `board` is an `IntArray(9)` with `0` = empty, `1` = "X", `-1` = "O".
- `humanSymbol` tracks which symbol the human currently controls (starts
  at `1` / X each new game); `currentTurn` tracks whose turn it is right
  now. These are separate on purpose, so sides can be swapped mid-game.
- **Switch Sides**: only active on the human's own turn. Clicking it
  flips `humanSymbol`, which means the symbol whose turn it currently is
  no longer belongs to the human — so the AI immediately plays that
  move. Turn then passes back to the human, now playing as the opposite
  symbol.
- When it's the AI's turn, the board is multiplied by `currentTurn`
  before being fed to the network, exactly matching the
  `board * current_player` perspective trick used during training
  (`TicTacToeEnv.get_state()`), so the AI always sees "my pieces" as `+1`
  regardless of whether it's currently playing X or O.
- `forward()` in `MainActivity.kt` does the two matrix multiplies by
  hand: `Linear(9, hidden) -> ReLU -> Linear(hidden, 9)`, mirroring
  `TicTacNet.forward()` in the Python code.
- Illegal moves are masked out before taking the `argmax`, same as the
  masking fix applied during training.
- `checkWinner()` mirrors the Python `check_winner()` logic exactly
  (same 8 winning lines).

## Notes / things to double check if you change the architecture later

- If you retrain with a different `hidden_size`, no Kotlin code changes
  are needed — `forward()` reads `fc1Bias.size` to determine the hidden
  layer size dynamically. Just re-export and re-copy `weights.json`.
- If you change the network architecture itself (extra layers, different
  activation, etc.), `forward()` in `MainActivity.kt` will need matching
  changes, since it's a direct hand-transcription of the PyTorch forward
  pass rather than a generic model loader.
