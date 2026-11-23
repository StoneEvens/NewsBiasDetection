"""Policy Frames Codebook 代碼表（Boydstun et al., 2014），全組共用。

程式一律比對代碼，名稱只給人看。1–14 為框架，15 為其他。
"""
FRAMES: dict[int, str] = {
    1: "Economic",
    2: "Capacity and resources",
    3: "Morality",
    4: "Fairness and equality",
    5: "Legality, constitutionality and jurisprudence",
    6: "Policy prescription and evaluation",
    7: "Crime and punishment",
    8: "Security and defense",
    9: "Health and safety",
    10: "Quality of life",
    11: "Cultural identity",
    12: "Public opinion",
    13: "Political",
    14: "External regulation and reputation",
    15: "Other",
}

FRAME_CODES = tuple(range(1, 15))  # 模型判斷的 14 個框架，不含 15

# 程式與資料裡用的框架名稱（提議 D-005）：與 Cook et al. (2025) 標籤欄名相同，
# 也是語言模型回答時用的鍵。代碼只用來對照協作規範。
FRAME_KEYS: dict[int, str] = {
    1: "Economic",
    2: "Capacity_and_resources",
    3: "Morality",
    4: "Fairness_and_equality",
    5: "Legality_Constitutionality_and_jurisprudence",
    6: "Policy_prescription_and_evaluation",
    7: "Crime_and_punishment",
    8: "Security_and_defense",
    9: "Health_and_safety",
    10: "Quality_of_life",
    11: "Cultural_identity",
    12: "Public_opinion",
    13: "Political",
    14: "External_regulation_and_reputation",
}
FRAME_NAMES = tuple(FRAME_KEYS.values())
CODE_OF = {k: c for c, k in FRAME_KEYS.items()}
MAX_FRAMES_PER_ARTICLE = 3
