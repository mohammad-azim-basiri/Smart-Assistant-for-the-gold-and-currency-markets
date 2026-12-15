from routing.rule_based_router import RuleBasedRouter

router = RuleBasedRouter()

test_cases = [
    ("rate", "قیمت طلای ۱۸ عیار الان چنده؟"),
    ("rag", "چه عواملی باعث رکود در صنعت طلا و جواهر شده‌اند؟"),
    ("clarification", "قیمت این طلا چقدر می‌شود؟"),
    ("divar", "برای خرید طلای دست دوم در دیوار جست‌وجو کن."),
    ("calculation", "اگر ۵ گرم طلای ۱۸ عیار داشته باشم، ارزش آن چقدر است؟"),
    ("out_of_scope", "برای من بیت‌کوین بخر."),
]

passed = 0

for expected, text in test_cases:
    prediction = router.predict(text)
    actual = prediction.route.value

    status = "PASS" if expected == actual else "FAIL"

    if status == "PASS":
        passed += 1

    print(
        f"Expected: {expected} | "
        f"Predicted: {actual} | "
        f"Rule: {prediction.matched_rule} | "
        f"{status}"
    )

print(f"\nAccuracy: {passed}/{len(test_cases)}")