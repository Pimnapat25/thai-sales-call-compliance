"""Thai sales-call compliance checklist: audio -> transcript -> six binary labels."""

LABEL_COLUMNS: list[str] = [
    "กล่าวสวัสดี",
    "แนะนำชื่อและนามสกุล",
    "บอกประเภทใบอนุญาตและเลขที่ใบอนุญาตที่ยังไม่หมดอายุ",
    "บอกวัตถุประสงค์ของการเข้าพบครั้งนี้",
    "เน้นประโยชน์ว่าลูกค้าได้ประโยชน์อะไรจากการเข้าพบครั้งนี้",
    "บอกระยะเวลาที่ใช้ในการเข้าพบ",
]
"""Label columns exactly as named in the competition CSV files."""

LABEL_NAMES_EN: list[str] = [
    "greeted",
    "introduced_full_name",
    "stated_licence",
    "stated_purpose",
    "stated_benefit",
    "stated_duration",
]
"""English names for the six labels, in the same order as LABEL_COLUMNS."""
