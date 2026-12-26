// Textes écrits par app.js, en français et en anglais. Les textes fixes sont dans index.html et en/index.html.
"use strict";

const STRINGS = {
  fr: {
    locale: "fr-FR",
    million: " M",
    thousand: " k",
    classes: ["sol", "bâtiment", "poteau, panneau, feu", "potelet", "poubelle", "barrière", "piéton", "voiture", "végétation"],
    quote: (s) => `«\u00a0${s}\u00a0»`,
    modes: { ptv3: "Point Transformer V3", pn2: "PointNet++", errors: "Erreurs du modèle" },
    left: { truth: "Vérité terrain", refl: "Relevé brut" },
    series: { ptv3: "Point Transformer V3", pn2: "PointNet++ réentraîné" },
    zone: (city, n) => `${city}, zone ${n}`,

    loading: "Chargement des vues…",
    loadError: "Vues non chargées. Choisissez la zone à nouveau pour réessayer.",
    dataError: (why) => `Impossible de charger les données de la démo (${why}).`,
    pause: "Pause",
    play: "Tourner",
    split: (left, a, right, b) => `${a} ${left}, ${b} ${right}`,
    rightPoint: "point juste",
    wrongPoint: "point mal classé, grossi",
    tabUnseen: "sans vérité terrain",
    tabScore: (p) => `${p} justes`,

    ariaTruth: (zone, list) => `Vérité terrain, ${zone}. ${list}`,
    ariaRaw: (zone) => `Relevé brut, ${zone}, intensité du retour laser en niveaux de gris.`,
    ariaErrors: (zone, p) => `Erreurs de Point Transformer V3, ${zone} : ${p} des points mal classés, en rouge.`,
    ariaPrediction: (model, zone, list) => `Prédiction ${model}, ${zone}. ${list}`,

    score: "Score",
    noScore: "aucun : pas de vérité terrain publique",
    streetMiou: (street) => `mIoU sur toute la rue (${street})`,
    zoneAccuracy: "Points justes dans la zone",
    zonePoints: "Points de la zone",
    model: "Modèle",
    trainedOn: "Entraîné sur",
    fourStreets: "les quatre rues annotées de Paris et de Lille",

    unseenNote:
      "Cette ville est absente de l'entraînement et ses étiquettes ne sont pas publiques : la prédiction ne peut pas être notée. " +
      "À gauche de la ligne, l'intensité du retour laser, sans annotation.",
    note: (ptv3, pn2) => `Point Transformer V3 : ${ptv3} de points justes ; PointNet++ réentraîné : ${pn2} de points justes`,
    noteError: (n, truth, pred) => ` ; erreur la plus fréquente de PTv3 : ${n} points de ${truth} classés en ${pred}`,
    barTruth: "Vérité",
    pointsTruth: (n) => `${n} points réels`,
    pointsBy: (n, model) => `${n} points prédits par ${model}`,
    barAriaTruth: (list) => `Points réels : ${list}`,
    barAriaBy: (model, list) => `Points prédits par ${model} : ${list}`,
    share: (points, p) => `${points}, soit ${p}`,
    absent: "absente de cette zone",
    ignored: "non classé (exclu)",
    ignoredTitle: "points exclus du score",

    lead: (city, points, train) =>
      `Rue de test à ${city}, ${points} points, absente de l'entraînement : les deux modèles ont appris sur ${train}. ` +
      "Chaque point reçoit une prédiction ; les points « non classés » sont exclus, comme dans le benchmark.",
    tiles: (ground, seeds) => [
      ["mIoU, Point Transformer V3", `moyenne de l'IoU des neuf classes, puis de ${seeds} entraînements ; ± écart-type`],
      ["mIoU, PointNet++ réentraîné", "même rue, mêmes données, même évaluation"],
      ["Précision globale, PTv3", `le sol fait à lui seul ${ground} des points`],
    ],
    iouAria: (name, a, b) => `${name} : IoU ${a} pour PTv3, ${b} pour PointNet++`,
    iouTip: (name, a, b, n) => `<strong>${name}</strong><br>PTv3 : IoU ${a}<br>PointNet++ : IoU ${b}<br>${n} points réels`,
    matrixAria: "Matrice de confusion de Point Transformer V3, normalisée par ligne",
    corner: "réel \\ prédit",
    cellTip: (truth, pred, n, p) => `Réel <strong>${truth}</strong> → prédit <strong>${pred}</strong><br>${n} points, soit ${p} des points ${truth}`,
    tableHead: ["Classe", "Points réels", "IoU PTv3", "IoU PTv3 sans pré-entraînement", "IoU PointNet++"],

    weak: (name, iou, p, other) => `${name} (IoU ${iou}, ${p} de ses points pris pour ${other})`,
    and: " et ",
    limits: (weak, ground, ptv3, scratch) => [
      "<strong>La rue de test n'a jamais été vue.</strong> Les hyperparamètres ont été fixés avant toute évaluation et c'est le modèle de la dernière étape qui est noté : aucune rue de test n'a servi à les régler. Chaque score est la moyenne de trois entraînements (graines 0, 1 et 2). Les zones affichées plus haut viennent de la graine 0.",
      `<strong>Ce qu'apportent les poids pré-entraînés.</strong> Sans eux, le même réseau atteint ${scratch} de mIoU sur cette rue, contre ${ptv3} avec. Cet essai n'a qu'une graine : sur Lille2, l'écart est du même ordre que la variation entre graines. Son taux d'apprentissage a été corrigé après une première tentative qui classait tout en « sol ».`,
      `<strong>Les classes les plus difficiles ici sont</strong> ${weak}.`,
      `<strong>La précision globale flatte les modèles.</strong> Le sol fait ${ground} des points : le reconnaître suffit à afficher une précision élevée. Le mIoU, qui pèse autant un potelet qu'une façade, est l'indicateur à retenir.`,
      "<strong>Ces chiffres ne se comparent pas au classement officiel du benchmark</strong>, calculé sur trois autres rues (Ajaccio et Dijon) dont les étiquettes ne sont pas publiques.",
    ],
  },

  en: {
    locale: "en-GB",
    million: "M",
    thousand: "k",
    classes: ["ground", "building", "pole, sign, traffic light", "bollard", "bin", "barrier", "pedestrian", "car", "vegetation"],
    quote: (s) => `"${s}"`,
    modes: { ptv3: "Point Transformer V3", pn2: "PointNet++", errors: "Model errors" },
    left: { truth: "Ground truth", refl: "Raw scan" },
    series: { ptv3: "Point Transformer V3", pn2: "PointNet++, retrained" },
    zone: (city, n) => `${city}, area ${n}`,

    loading: "Loading the views…",
    loadError: "The views did not load. Pick the area again to retry.",
    dataError: (why) => `The demo data did not load (${why}).`,
    pause: "Pause",
    play: "Rotate",
    split: (left, a, right, b) => `${a} ${left}, ${b} ${right}`,
    rightPoint: "correct point",
    wrongPoint: "wrong point, enlarged",
    tabUnseen: "no ground truth",
    tabScore: (p) => `${p} correct`,

    ariaTruth: (zone, list) => `Ground truth, ${zone}. ${list}`,
    ariaRaw: (zone) => `Raw scan, ${zone}, laser return intensity in shades of grey.`,
    ariaErrors: (zone, p) => `Point Transformer V3 errors, ${zone}: ${p} of points misclassified, in red.`,
    ariaPrediction: (model, zone, list) => `${model} prediction, ${zone}. ${list}`,

    score: "Score",
    noScore: "none: no public ground truth",
    streetMiou: (street) => `mIoU on the whole street (${street})`,
    zoneAccuracy: "Correct points in this area",
    zonePoints: "Points in this area",
    model: "Model",
    trainedOn: "Trained on",
    fourStreets: "the four labelled streets of Paris and Lille",

    unseenNote:
      "This city is not in the training data and its labels are not public, so the prediction cannot be scored. " +
      "Left of the line is the laser return intensity, with no labels.",
    note: (ptv3, pn2) => `Point Transformer V3 gets ${ptv3} of points right, retrained PointNet++ ${pn2}`,
    noteError: (n, truth, pred) => `. The most common PTv3 error: ${n} points of ${truth} classified as ${pred}`,
    barTruth: "Truth",
    pointsTruth: (n) => `${n} actual points`,
    pointsBy: (n, model) => `${n} points predicted by ${model}`,
    barAriaTruth: (list) => `Actual points: ${list}`,
    barAriaBy: (model, list) => `Points predicted by ${model}: ${list}`,
    share: (points, p) => `${points}, or ${p}`,
    absent: "not in this area",
    ignored: "unclassified (excluded)",
    ignoredTitle: "points left out of the score",

    lead: (city, points, train) =>
      `Test street in ${city}, ${points} points, not in the training data: both models learned on ${train}. ` +
      "Every point gets a prediction; unclassified points are left out, as in the benchmark.",
    tiles: (ground, seeds) => [
      ["mIoU, Point Transformer V3", `mean IoU over the nine classes, then over ${seeds} training runs; ± standard deviation`],
      ["mIoU, retrained PointNet++", "same street, same data, same evaluation"],
      ["Overall accuracy, PTv3", `ground alone makes up ${ground} of the points`],
    ],
    iouAria: (name, a, b) => `${name}: IoU ${a} for PTv3, ${b} for PointNet++`,
    iouTip: (name, a, b, n) => `<strong>${name}</strong><br>PTv3: IoU ${a}<br>PointNet++: IoU ${b}<br>${n} actual points`,
    matrixAria: "Confusion matrix of Point Transformer V3, normalised by row",
    corner: "actual \\ predicted",
    cellTip: (truth, pred, n, p) => `Actual <strong>${truth}</strong> → predicted <strong>${pred}</strong><br>${n} points, or ${p} of ${truth} points`,
    tableHead: ["Class", "Actual points", "IoU PTv3", "IoU PTv3, no pretraining", "IoU PointNet++"],

    weak: (name, iou, p, other) => `${name} (IoU ${iou}, with ${p} of its points taken for ${other})`,
    and: " and ",
    limits: (weak, ground, ptv3, scratch) => [
      "<strong>The models never saw the test street.</strong> Hyperparameters were fixed before any evaluation and the model from the last step is the one scored, so no test street was used for tuning. Each score is the mean of three training runs (seeds 0, 1 and 2). The areas shown above come from seed 0.",
      `<strong>What the pretrained weights bring.</strong> Without them, the same network reaches ${scratch} mIoU on this street, against ${ptv3} with them. That run has a single seed: on Lille2, the gap is about as large as the spread between seeds. Its learning rate was corrected after a first attempt that labelled everything as ground.`,
      `<strong>The hardest classes here are</strong> ${weak}.`,
      `<strong>Overall accuracy flatters the models.</strong> Ground makes up ${ground} of the points, so recognising it is enough for a high accuracy. Read the mIoU first: it gives a bollard as much weight as a façade.`,
      "<strong>These figures cannot be compared with the official benchmark ranking</strong>, which uses three other streets (Ajaccio and Dijon) whose labels are not public.",
    ],
  },
};
