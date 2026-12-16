"""Pemetaan label afek DAiSEE (0-3) ke tiga kelas FocusLens."""

CLASSES = ("Fokus", "Bosan", "Terdistraksi")
AFFECTS = ("Boredom", "Engagement", "Confusion", "Frustration")


def map_label(boredom: int, engagement: int) -> str:
    # Distraksi dicek lebih dulu agar kelas terkecil tidak tertelan Bosan.
    if engagement <= 1:
        return "Terdistraksi"
    if boredom >= 2:
        return "Bosan"
    return "Fokus"
