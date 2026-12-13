# Lernstand und Prüfungsplan

Stand: 13.12.2026. Grundlage: Git-Historie (Commits mit `Co-Authored-By: Claude` = mit Claude
entstanden), der aktuelle Code, die Notebooks und die Altklausuren I2DL SS 2025 und
AI for Medicine I (Feb. 2025).

**Legende:** ✅ von dir · 🤖 von Claude · ⬜ noch offen · 📖 vorgegeben (nur lesen)

---

## Prüfungen

| Datum | Prüfung | Format |
|-------|---------|--------|
| **Mo 08.02.2027** | I2DL (IN2346) | 90 min, 90 Punkte, 8 Aufgaben. Schriftliche Antworten **mit Begründung**. MC: beliebig viele Kreuze richtig, 2 Punkte nur wenn alle Kästchen stimmen. Hilfsmittel: nur ein Wörterbuch. |
| **Do 11.02.2027** | AI for Medicine I | 90 min, 75 Punkte, 5 Aufgaben. Single Choice (genau 1 Kreuz). **1 handgeschriebenes A4-Blatt** (beidseitig), kein Taschenrechner. |

**Strategie:** I2DL ist der Schwerpunkt. Es ist die schwerere Prüfung und das Fundament.
Der Deep-Learning-Teil von AIM (ca. 36/75 Punkte: CNN/ResNet/RNN/LSTM/Transformer, U-Net,
UNETR, TransUNet) folgt daraus. Die andere Hälfte von AIM ist **kein** Deep Learning
(Segmentierungs-Metriken, Registrierung, Privacy/DP, Fairness) und kommt nicht von selbst:
dafür **eine feste AIM-Session pro Woche**, und das Cheat Sheet ist **vor dem 08.02.** fertig.

### Fahrplan bis zur Prüfung

| Zeitraum | I2DL | AIM (1 Session/Woche) |
|----------|------|------------------------|
| **14.–20.12.** | Vorlesungen 2–9 aufholen, Ex04–Ex09 selbst nachvollziehen (Wochenplan unten) | Block 1: Segmentierung (Anwendungen, Probleme, Metriken Dice/IoU) |
| 21.12.–10.01. | Neue Vorlesungen (Kap. X–XII: CNN-Architekturen, RNN/LSTM, Transformer) + Ex10/11 | Block 2: Registrierung · Block 3: Privacy/DP |
| 11.01.–31.01. | Altklausuren unter Zeitdruck, Antworten **ausformuliert** | Block 4: Fairness · Cheat Sheet fertig schreiben |
| 01.02.–07.02. | Nur I2DL: Schwachstellen wiederholen | – |
| 08.02. | **Prüfung I2DL** | |
| 09.–10.02. | | AIM-Altklausur mit Cheat Sheet, nur die AIM-eigenen Blöcke wiederholen |
| 11.02. | | **Prüfung AIM** |

### Material

- **Summary:** OneDrive `20 Introduction to Deep Learning/20 Exam Prep/[studocu.com] - I2DL
  Lecture Notes 2025 ...pdf`. Kapitel = Vorlesungen. Seitenangaben unten sind die
  **gedruckten** Seitenzahlen (PDF-Seite = gedruckte Seite + 1).
  I 1–8 · II 9–14 · III 15–18 · IV 19–23 · V 24–29 · VI 30–33 · VII 34–37 · VIII 38–40 ·
  IX 41–46 · X 47–53 · XI 54–56 · XII 57–62 · XIII (Prüfungsfragen) 63–64
- **Folien:** In `00 Lecture` liegt nur `1.Intro.pdf`. ⬜ **Folien 2–9 herunterladen, bevor
  du Mittwoch nach Ulm fährst** (im Zug offline).
- **Altklausuren:** I2DL SS 2025 und AIM Feb. 2025 (studocu). Im AIM-PDF sind schon Kreuze
  eines Vorbesitzers. Die meisten stimmen, aber nicht blind übernehmen: 3a (VGG vs. ResNet)
  ist strittig, 2a passt nicht sauber zum Diagramm, 2d und 2g sind leer.
  ⬜ Beide PDFs nach `20 Exam Prep` legen.

---

## Woche 14.–20.12. – I2DL-Blöcke aus dem Kalender

Jeder Block: **erst** Summary/Folien, **dann** Code bzw. Papier, **zum Schluss** die
passenden Altklausur-Aufgaben (I2DL SS25) schriftlich mit Begründung beantworten.
Kontrollwerte stehen jeweils am Ende, erst danach nachschauen.

### Block 1 – Vorlesungen 2–3: ML-Grundlagen, Neuronale Netze (Mo 16–19, **Start schon heute nach dem Mittag möglich**)

Summary **Kap. II (S. 9–14)** und **Kap. III (S. 15–18)**.

1. Lesen, dabei auf Papier:
   - Lineare Regression: Modell, MSE-Loss, geschlossene Lösung
   - Maximum Likelihood: Gaussian-Annahme → MSE; Bernoulli → BCE. Welche Annahmen macht ML?
     (i.i.d.!)
   - Logistische Regression: Sigmoid, warum eine Wahrscheinlichkeit herauskommt
   - Neuronales Netz als Computational Graph: Forward Pass für ein 2-Layer-Netz einmal mit
     Shapes durchrechnen
   - Loss-Funktionen: L1 vs. L2, BCE, Softmax + Cross-Entropy
2. Notebook Ex05, Zelle 36 (Task: Reason, **„recurrent EXAM question“**): ⬜ die Antwort
   reinschreiben, warum der erste Loss ≈ −log(0.1) ≈ 2.30 ist.
3. Altklausur I2DL SS25, schriftlich:
   - **2.2** Erster Loss bei 20 Klassen?
   - **3.5** Ist f(z) = −0.25z eine geeignete Aktivierung?
   - **4.2** 2000 Katzen, 200 Hunde: Problem? Sinnvolle α, β?
4. Summary S. 63, Prüfungsfragen-Liste: die Fragen zu ML-Annahmen, Sigmoid, Bernoulli,
   Softmax, L1 vs. L2, BCE, Cross-Entropy, Score Function und Aktivierungsfunktion mündlich
   beantworten.

**Fertig, wenn** du die BCE aus der Bernoulli-Likelihood herleiten kannst und 2.2/3.5/4.2
ohne Nachschauen sitzen.

<details><summary>Kontrollwerte</summary>

- 2.2: ≈ −ln(1/20) = ln 20 ≈ 3.0 (zufällige Initialisierung → jede Klasse ≈ 1/20)
- 3.5: nein, linear → mehrere Layer kollabieren zu einer einzigen linearen Abbildung
- 4.2: Netz lernt „immer Katze“ (91 % Accuracy ohne etwas zu lernen); z. B. α = 1, β = 10
  (inverse Klassenhäufigkeit)
</details>

### Block 2 – Vorlesung 4: Backprop + Ex04 (Di 08–11:30)

Summary **Kap. IV (S. 19–23)**.

1. Auf Papier: dL/dW für Sigmoid + BCE herleiten, bis `(ŷ − y)/N` und `Xᵀ(ŷ − y)/N`
   herauskommen.
2. Ex04 ist inzwischen mit Claude implementiert (Commit `2d76579`). **Selbst neu schreiben:**
   die Code-Zeilen unter den Notizen in `classifier.py` (`sigmoid`, `forward`, `backward`),
   `loss.py` (`BCE.backward`), `optimizer.py` (`step`) und `solver.py` (`_step`) löschen,
   neu schreiben, Notebook-Tests laufen lassen. Mit `git diff` vergleichen.
3. Altklausur: **3.3** (Softmax-CE-Gradient, was cachen), **4.1** (Shapes),
   **4.3** (Gradienten des Linear-Layers), **4.4** (z₂ ≈ 10⁶).

<details><summary>Kontrollwerte</summary>

- 3.3: ∂L/∂z_k = y_k − 1[k = 3]; Softmax-Ausgaben y_k cachen
- 4.1: W₁ (d, 3wh), b₁ (d, 1), W₂ (1, d), b₂ (1, 1). **RGB → Faktor 3!**
- 4.3: ∂L/∂W₁ = ∂L/∂z₁ · xᵀ, ∂L/∂b₁ = ∂L/∂z₁, ∂L/∂x = W₁ᵀ · ∂L/∂z₁. ∂L/∂x wird fürs
  Training nicht gebraucht (x ist Eingabe, davor keine Parameter)
- 4.4: Sigmoid gesättigt, σ'(z₂) ≈ 0 → alle Gradienten ≈ 0
</details>

### Block 3 – Vorlesungen 5–6: SGD, Optimierer, Training I + Ex05/Ex06 (Di 14–19)

Summary **Kap. V (S. 24–29)** und **Kap. VI (S. 30–33)**.

1. Ex05 auf Papier: `affine_backward` mit Shapes herleiten, (N, D) @ (D, M) usw.
   Momentum-Update einmal von Hand für 2 Schritte.
2. Ex06: `LeakyRelu` und `Tanh` (Forward/Backward) neu schreiben, L2-Regularisierung im
   `ClassificationNet` nachvollziehen (Loss `+ λΣW²`, Gradient `+ 2λW`).
3. Altklausur: **1.1** (oszillierende Updates), **1.7** (Train/Val/Test), **2.3**
   (Train ↓, Val ↑), **3.1** (Adam), **3.2** (Newton), **5.2** (anderer Split),
   **5.3** (L2 bei dünn besetzten Gewichten).

<details><summary>Kontrollwerte</summary>

- 1.1: Learning Rate senken ✓, anderen Optimizer ✓ (kleinere Batch = mehr Rauschen ✗)
- 1.7: disjunkte Sets ✓, Shuffling vor dem Split ✓; Augmentation auf Val ✗, Test für
  Early Stopping ✗
- 3.1: Momentum (glättet die Richtung) + RMSProp (adaptive Schrittweite pro Parameter
  durch Teilen durch √(laufendes Mittel von g²))
- 3.2: L' = 2θ − 6, H = 2 → θ₁ = 0 − (−6)/2 = 3, θ₂ = 3 (quadratisch → Newton in 1 Schritt)
- 5.2: nein, Architektur und Split gleichzeitig geändert, und 200 Val-Bilder sind zu
  wenig/anderer Val-Satz → nicht vergleichbar
- 5.3: L2 bestraft große Gewichte quadratisch → viele kleine, gleichmäßiger verteilte
  Gewichte statt weniger großer; weniger Overfitting
</details>

### Block 4 – Vorlesung 7: Training II + Ex07 `1_pytorch` (Mi 12–16)

Summary **Kap. VII (S. 34–37)**: Output + Loss, Aktivierungsfunktionen, Initialisierung.

1. Ex07 ist optional und unbearbeitet: `exercise_07/1_pytorch.ipynb` durcharbeiten. Ziel:
   Tensor, Autograd, `nn.Module`, Trainingsschleife. Das ist genau die Schleife aus Ex09.
2. Altklausur: **1.4** (Initialisierung), **3.4** (Dead ReLU).

<details><summary>Kontrollwerte</summary>

- 1.4: BN mildert schlechte Init ✓, Xavier schlecht mit ReLU ✓, Kaiming nur fan_in ✓;
  Kaiming „Input und Output“ ✗
- 3.4: ReLU-Neuron mit dauerhaft negativem Input → Gradient 0 → lernt nie wieder.
  Lösung: LeakyReLU (oder kleinere LR, gute Init)
</details>

### Block 5 – Vorlesungen 8–9: Training III, Einführung CNNs (Mi 17–22, Zug nach Ulm → **offline**)

Summary **Kap. VIII (S. 38–40)** und **Kap. IX (S. 41–46)**. Folien vorher laden!

1. Auf Papier: Output-Größe `(W + 2P − K)/S + 1`, Parameter eines Conv-Layers
   `(K·K·C_in + 1)·C_out`, Receptive Field Schicht für Schicht.
2. Ex09 gedanklich nachrechnen: 1×96×96 → … → 256×6×6, warum 2.76 Mio. Parameter
   (fast alles in `Linear(9216, 256)`).
3. Altklausur: **1.5**, **1.6**, **1.9**, **2.1** (BN mit Batch 1), **2.5** (Stride),
   **6.1**, **6.2**, **6.4**, **5.4–5.6** (Transfer Learning).

<details><summary>Kontrollwerte</summary>

- 1.5: nur Batch Norm (γ, β)
- 1.6: nur „translation equivariant“ ✓ (Padding ändert die Parameterzahl nicht)
- 2.1: Varianz einer Batch mit 1 Sample = 0 → Ausgabe ≈ 0 bzw. β, Statistik bedeutungslos
- 2.5: (32 + 2 − 3)/s + 1 = 8 → s = 4; Stride > Kernel → Pixel werden übersprungen,
  Information geht verloren
- 6.1: Option 1 (3·3·3 + 1)·N = 28N, Option 2 (11·11·3 + 1)·N = 364N
- 6.2: Option 1: 3 → 5 → 6; Option 2: 11 → 19 → 51
</details>

### Block 6 – Redo Ex08 & Ex09 (Do 08–13)

Ex08/09 sind mit Claude implementiert. Selbst neu schreiben, **nur mit den Notizen**:

```bash
git switch -c redo-ex08-ex09
# Notiz-Versionen ohne Implementierung zurückholen
git checkout e492908 -- exercise_08/exercise_code/models.py
git checkout 3013933 -- exercise_09/exercise_code/networks/keypoint_nn.py exercise_09/exercise_code/layers.py
```

1. Ex08 `models.py`: Encoder, Decoder, Classifier, Optimizer, Training/Validation Step.
2. Ex08 optional `layers.py` (**noch nie implementiert**): `batchnorm_backward`,
   `dropout_forward`, `dropout_backward`. Prüfungsrelevant: Dropout skaliert im Training
   mit 1/p (inverted dropout), im Test nicht.
3. Ex09 `KeypointModel` + `spatial_batchnorm_forward/backward`, Score ≥ 100.
4. Vergleich mit `git diff master`. Den Branch danach verwerfen oder behalten.

### Puffer (Sa 13–17, So 10–14)

- Erst Rückstand aus Block 1–6 aufholen.
- Wenn alles sitzt, Sa: I2DL-Altklausur P2, P3, P6.1–6.2, die bis Kap. IX abgedeckt sind,
  einmal komplett ausformuliert unter Zeit.
- So: **AIM Block 1 (Segmentierung)**, ca. 2 h. Damit das Cheat Sheet beginnen (Dice, IoU,
  Sensitivity/Specificity, warum Accuracy bei kleinem ROI täuscht).

**Später (Kap. X–XII):** 1.2, 1.3, 1.8, 2.4, 2.6, 2.7, 6.3, 6.5, 6.6, P7 (RNN/Transformer),
P8 (Audio).

---

## AIM – was nicht aus I2DL folgt (≈ 39 von 75 Punkten)

| Block | Inhalt | Auf das Cheat Sheet |
|-------|--------|---------------------|
| 1 Segmentierung | Anwendungen, Probleme (Leakage, Anisotropie, Artefakte), Metriken auf kleinem vs. großem ROI | Dice, IoU, Sens/Spec, AHD; wann welche Metrik täuscht |
| 2 Registrierung | Ähnlichkeitsmaße mono-/multimodal, Regularisierung, affine Matrix, Freiheitsgrade, DL vs. klassisch | MI/MIND/NGF multimodal, CC nur monomodal; 2D rigide 3, 3D rigide 6; affin = (s·R, t) in homogenen Koordinaten |
| 3 Privacy | FL-Probleme, non-IID, homomorphe Verschlüsselung, Linkage-Angriffe, DP-Definition, Side Channel, DP-SGD | ε-DP-Ungleichung; Randomized Response → ε = ln 3; Clipping = beschränkte Sensitivität |
| 4 Fairness | Demographic Parity, Equal Opportunity, Equalized Odds aus Tabelle, Reweighting | Definitionen (TPR/FPR gleich); w = P_erw(Y)·P_erw(A) / P_beob(Y, A) |

Überschneidung mit I2DL (kommt durch die I2DL-Vorbereitung): AIM P3 komplett (16 Punkte),
P1 d–g (U-Net, nnU-Net, SETR/TransUNet/CoTr, UNETR; nur die Namen sind AIM-eigen),
Reweighting ≈ I2DL 4.2.

---

## Kurzfassung Exercises

| Ex | Thema | Stand | Lücke? |
|----|-------|-------|--------|
| 01 | Notebooks, numpy, Abgabe-Workflow | ✅ alles | nein |
| 02 | – (nicht im Repo) | – | – |
| 03 | Dataset, DataLoader, Transforms | ✅ DataLoader, Transforms; 🤖 `__getitem__` | klein |
| 04 | Logistische Regression, BCE, Backprop, GD, Solver | 🤖 alles (25.11., `2d76579`) | **groß**: selbst nachrechnen → Block 2 |
| 05 | NN aus Bausteinen: Affine, ReLU, Momentum | 🤖 alles; ⬜ Reasoning-Frage 2.30 | **groß** → Block 1 + 3 |
| 06 | Tuning, L2, ≥ 48 % CIFAR-10 | 🤖 LeakyReLU, Tanh, MyOwnNetwork, Tuning (~56 % val) | mittel → Block 3 |
| 07 | PyTorch, TensorBoard (optional) | ⬜ unbearbeitet | → Block 4 |
| 08 | Autoencoder, Transfer Learning | 🤖 Autoencoder + Classifier (68 % val); ⬜ optional BN-Backward, Dropout | → Block 6 |
| 09 | CNN Facial Keypoints, Spatial BN | 🤖 alles (Score 269.7, Abgabe ≥ 100) | → Block 6 |

Ex04–09 laufen und sind abgabefertig, aber fast alles davon hat Claude geschrieben. Die
Prüfung fragt genau diesen Stoff **von Hand** ab (I2DL P3.3, P4, P6: ca. 30 Punkte).
Deshalb wird jede Exercise in der Woche 14.–20.12. einmal selbst nachvollzogen.

---

## Exercise 01 – Einführung

**Was du gemacht hast:** ✅ `Dummy.forward` (`x = 100`), Notebook durchgearbeitet, Abgabe.

**Lernziel:**
- Jupyter-Notebooks, Imports, `%autoreload`
- numpy-Grundlagen: Arrays, Shapes, Broadcasting, Vektorisierung statt Schleifen
- Ablauf: Code in `exercise_code/` → Modell speichern → `submit_exercise` → Zip hochladen

---

## Exercise 03 – Daten: Dataset, DataLoader, Transforms

**Was du gemacht hast:**
- 🤖 `ImageFolderDataset.__len__` und `__getitem__`, Notizen zu `make_dataset`
  (Commit `d342918`). Den `__getitem__` hast du danach selbst vereinfacht.
- ✅ `DataLoader.__iter__`: Shuffle über Indizes, Batches bauen, `drop_last`,
  Liste von Dicts → Dict von Arrays, `yield` (Commit `e28016b`)
- ✅ `DataLoader.__len__`: `//` plus Restbatch je nach `drop_last`
- ✅ `RescaleTransform`: lineares Umskalieren von [0, 255] nach [0, 1]
- ✅ `compute_image_mean_and_std`: Mittelwert und Std pro Kanal, `axis=(0, 1, 2)`
- ✅ `NormalizeTransform`: `(x - mean) / std`

**Lernziel:**
- Trennung von *Dataset* (ein Sample per Index) und *DataLoader* (Batches, Shuffle)
- Lazy Loading von der Festplatte vs. alles im RAM
- Vorverarbeitung: Rescale, Normalisierung auf Mittelwert 0 und Std 1, Transforms als
  aufrufbare Klassen
- Aufteilung in Train, Val und Test

---

## Exercise 04 – Logistische Regression (ein Neuron)

**Was du gemacht hast:**
- 🤖 Notizen (Erklärung, Pseudocode, Stolperfallen) zu allen TODOs
- 🤖 `BCE.forward` (Commit `ade5502`)
- 🤖 `Classifier.sigmoid`, `forward`, `backward`, `BCE.backward`, `Optimizer.step`,
  `Solver._step` (Commit `2d76579`, 25.11.)
- ⬜ selbst nachvollzogen → **Block 2**

**Lernziel**, also das Fundament für alles Weitere:
- **Modell:** `ŷ = σ(XW)`, die Sigmoid macht aus einem Score eine Wahrscheinlichkeit
- **Loss:** Binary Cross-Entropy `-[y log ŷ + (1-y) log(1-ŷ)]`, gemittelt über N
- **Backprop:** Kettenregel `dL/dW = dL/dŷ · dŷ/ds · ds/dW`. Hübsches Ergebnis:
  Sigmoid und BCE zusammen ergeben `(ŷ - y)/N`.
- **Cache:** Im Forward speichern, was der Backward braucht
- **Gradient Descent:** `W ← W - lr · dW`
- **Solver:** die Trainingsschleife pro Batch: forward → loss → backward → step

---

## Exercise 05 – Neuronale Netze aus Bausteinen

**Was du gemacht hast:**
- 🤖 `Sigmoid.forward` und `backward`
- 🤖 `Relu.forward` und `backward`
- 🤖 `affine_forward` und `affine_backward`
- 🤖 `SGDMomentum._update`
- ✅ Notebook ausgeführt
- ⬜ Reasoning-Frage „Warum ist der erste Loss ≈ −log(0.1) ≈ 2.30?“ (Zelle 36) ist noch
  nicht beantwortet → **Block 1**
- 📖 `CrossEntropyFromLogits` und `Adam` waren vorgegeben, nur lesen

**Lernziel:**
- **Modularer Backprop:** Jeder Layer hat `forward(x) → (out, cache)` und
  `backward(dout, cache) → dx`. Das Netz verkettet nur Layer, und die Kettenregel ergibt
  sich von selbst.
- **Aktivierungen** sind element-weise, deshalb ist der Backward `dout * f'(x)` mit `*` und
  nicht mit `@`.
  - Sigmoid: `σ' = σ(1−σ)` ist höchstens 0.25 → Vanishing Gradients
  - ReLU: `dout * (x > 0)`, der Gradient wird durchgelassen oder blockiert
- **Affine-Layer** `z = XW + b`:
  - `dx = dout @ Wᵀ`, `dW = Xᵀ @ dout`, `db = Σ_N dout`
  - Trick zum Herleiten: Jeder Gradient hat dieselbe Shape wie seine Variable.
  - Kein `/N` hier, das steckt schon im Loss.
- **Cross-Entropy mit Softmax:** Der Gradient ist `(p − onehot(y)) / N`.
- **Optimizer:**
  - SGD
  - Momentum: `v = βv − lr·dw`, `w += v`
  - Adam: Momentum plus adaptive Schrittweite pro Parameter plus Bias-Korrektur
- **Sanity Check:** Der erste Loss liegt bei ≈ ln(10) ≈ 2.30, weil das Netz bei
  zufälliger Initialisierung jeder Klasse etwa 1/10 gibt. **Prüfungsrelevant!**
  (I2DL SS25 Aufgabe 2.2 fragt dasselbe mit 20 Klassen.)

---

## Exercise 06 – Hyperparameter-Tuning und Regularisierung

**Was du gemacht hast:** 🤖 `LeakyRelu`, `Tanh`, `MyOwnNetwork` (He-Init), Tuning
(Relu, hidden 512, Adam lr 5e-4, reg 1e-3, Flip-Augmentation, ~56 % val; Commit `5b53e5e`).

| Neues Konzept | Wo im Code |
|---|---|
| L2-Regularisierung (Weight Decay): `L* = L + λ Σ W²`, Gradient `+ 2λW` | `ClassificationNet.forward` und `backward` |
| Hyperparameter: lr, reg, hidden_size, num_layer, Aktivierung, Optimizer, Batch-Size, Epochen | Notebook Kapitel 2 |
| Grid Search vs. Random Search (lr und reg **logarithmisch** sampeln) | `hyperparameter_tuning.py` |
| Early Stopping mit `patience` | `Solver.update_best_loss`, `Solver.train` |
| Learning-Rate-Decay pro Epoche | `Solver.train` |
| Data Augmentation | `RandomHorizontalFlip`, `ComposeTransform` |
| Overfitting erkennen: Train-Loss sinkt, Val-Loss steigt | Loss-Plots im Notebook |
| Test-Set nur einmal benutzen | Notebook Kapitel 4 |

---

## Exercise 07 – PyTorch (optional)

⬜ Unbearbeitet. `1_pytorch.ipynb` → **Block 4**. `2_tensorboard`, `3_Cifar10_Pytorch`
nur bei Zeit.

---

## Exercise 08 – Autoencoder und Transfer Learning

**Was du gemacht hast:** 🤖 Notizen + Implementierung (Commits `e492908`, `1fdc845`):
Encoder 784-256-128-20 mit BN + LeakyReLU, Decoder mit Sigmoid, Classifier mit Dropout,
Adam. Pretrained Classifier 68 % val / 74 % lokaler Test.
⬜ Optional `layers.py`: `batchnorm_backward`, `_alt`, `dropout_forward/backward` sind offen.

**Lernziel:**
- Unüberwachtes Pretraining auf vielen ungelabelten Bildern, dann Fine-Tuning mit wenigen
  Labels (= Transfer Learning, I2DL 5.5)
- Batch Norm: Normalisierung pro Feature über die Batch, γ und β lernbar; Train- vs.
  Test-Modus (Running Mean/Var)
- Dropout: zufällig Neuronen abschalten, nur im Training

---

## Exercise 09 – CNN für Facial Keypoints

**Was du gemacht hast:** 🤖 Notizen + Implementierung (Commits `3013933`, `096d767`):
4 Conv-Blöcke (Conv3×3 + BN + ReLU + MaxPool, 96 → 6), FC-Head mit Dropout und Tanh,
2.76 Mio. Parameter. Spatial Batch Norm über Reshape auf (N·H·W, C). Val Score 269.7.

**Lernziel:**
- Conv-Layer: Gewichte über das Bild geteilt → wenige Parameter; Pooling halbiert H, W
- Parameter zählen: Der erste Linear-Layer nach Flatten dominiert
- Spatial BN: eine Statistik pro **Kanal** über N, H, W
- Regression mit MSE statt Klassifikation; Augmentation nur, wenn die Labels mittransformiert
  werden

---

## Selbsttest (ohne nachzuschauen beantworten)

1. Warum `dout * s * (1 − s)` und nicht `dout @ …` im Sigmoid-Backward?
2. Welche Shape hat `dW` im Affine-Layer, und wie bekommst du sie aus `x` und `dout`?
3. Warum wird `db` über `axis=0` summiert?
4. Wo kommt das `1/N` im Gradienten her, und warum gehört es **nicht** in `affine_backward`?
5. Warum ist der erste Loss ≈ 2.30 (10 Klassen) bzw. ≈ 3.0 (20 Klassen)?
6. Was macht Momentum anders als SGD, und was passiert im allerersten Schritt?
7. Warum sampelt man die Learning Rate logarithmisch und nicht linear?
8. Woran erkennst du Overfitting, und welche Mittel helfen dagegen?
9. Warum darf man auf dem Test-Set nicht tunen?
10. Warum versagt Batch Norm bei Batch-Größe 1?
11. Wie viele Parameter hat ein Conv-Layer 3×3, 3 → 64 Kanäle? Ändert Padding daran etwas?
12. Wie wächst das Receptive Field bei Conv 3×3 → Conv 3×3 → MaxPool 2×2?
13. Was passiert mit den Gradienten, wenn die Sigmoid am Ausgang gesättigt ist?
