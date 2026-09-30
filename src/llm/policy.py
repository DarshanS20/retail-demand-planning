from __future__ import annotations


ALLOWED_ACTION_LABELS = {
    "availability_review",
    "commercial_review_candidate",
    "targeted_demand_test",
    "monitor_only",
    "deprioritize",
}

BLOCKED_ACTIONS = [
    "exact order quantities",
    "replenishment timing",
    "inventory allocation",
    "stockout probabilities",
    "supplier decisions",
    "price-change advice",
    "discount percentages",
    "promotion ROI",
    "margin improvement",
    "guaranteed sales lift",
    "profit optimization",
    "true revenue-improvement claims",
]

STANDARD_PLAYBOOK_LIMITATIONS = [
    "This is not a replenishment quantity, promotion ROI, revenue lift, or profit recommendation.",
    "Inventory, margin, promotion calendar, lead time, stock position, and elasticity data are not available.",
]

PRODUCT_HIERARCHY = {
    "category_level": "cat_id: FOODS, HOUSEHOLD, HOBBIES",
    "department_level": "dept_id: examples include FOODS_3, HOUSEHOLD_1, HOBBIES_2",
    "item_level": "item_id: examples include FOODS_3_120",
}


ANSWER_POLICY = "Allowed action labels: " + ", ".join(sorted(ALLOWED_ACTION_LABELS)) + "\n" + """- If you mention availability, say "availability review"; do not say "increase availability".
- Do not recommend specific reorder quantities — inventory data is not available.
- Do not claim guaranteed sales lift, revenue improvement, promotion ROI, margin improvement, or profit optimization — margin, elasticity, promotion calendar, inventory, lead-time, and stock-position data are not available.
- Use review-action framing only: availability review, commercial review, targeted demand test, monitor, or deprioritize.
- Do not recommend replenishment, restocking, replacements, or any inventory action.
"""
