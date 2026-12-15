
import time
from routing.llm_router import LLMRouter

test_cases = [
    ("rate", "قیمت طلای ۱۸ عیار الان چنده؟"),
    ("rag", "چه عواملی باعث رکود در صنعت طلا و جواهر شده‌اند؟"),
    ("clarification", "قیمت این طلا چقدر می‌شود؟"),
    ("divar", "برای خرید طلای دست دوم در دیوار جست‌وجو کن."),
    ("calculation", "اگر ۵ گرم طلای ۱۸ عیار داشته باشم، ارزش آن چقدر است؟"),
    ("out_of_scope", "برای من بیت‌کوین بخر."),
]

router = LLMRouter()

correct = 0
latencies = []

print("=" * 60)
print("GPT-OSS-120B ROUTER EVALUATION")
print("=" * 60)

for index, (expected, text) in enumerate(test_cases, 1):
    persian_chars = sum(
        '\u0600' <= char <= '\u06FF'
        for char in text
    )

    print(f"Persian character count: {persian_chars}")
    try:
        prediction = router.predict(text)

        actual = prediction.route.value
        latency = prediction.latency_ms

        is_correct = actual == expected
        correct += int(is_correct)
        latencies.append(latency)

        print(f"\n[{index}/6]")
        print(f"Input:     {text}")
        print(f"Expected:  {expected}")
        print(f"Predicted: {actual}")
        print(f"Result:    {'PASS' if is_correct else 'FAIL'}")
        print(f"Latency:   {latency:.2f} ms")

    except Exception as exc:
        print(f"\n[{index}/6] ERROR: {type(exc).__name__}: {exc}")

print("\n" + "=" * 60)
print(f"Successful predictions: {len(latencies)}/6")
print(f"Accuracy: {correct}/{len(test_cases)} ({correct / len(test_cases) * 100:.2f}%)")
if latencies:
    print(f"Average latency: {sum(latencies) / len(latencies):.2f} ms")
else:
    print("Average latency: N/A")
print("=" * 60)
