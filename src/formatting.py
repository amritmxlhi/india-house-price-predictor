"""Indian rupee formatting: lakh / crore and Indian digit grouping."""


def format_inr(value: float) -> str:
    """Short form: 8550000 -> '₹85.5 Lakh', 12500000 -> '₹1.25 Cr'."""
    v = float(value)
    if v >= 99.95e5:
        return f"₹{v / 1e7:.2f} Cr"
    if v >= 1e5:
        return f"₹{v / 1e5:.1f} Lakh"
    return f"₹{v:,.0f}"


def group_indian(value: float) -> str:
    """Indian digit grouping: 8550000 -> '85,50,000'."""
    n = int(round(float(value)))
    sign, digits = ("-" if n < 0 else ""), str(abs(n))
    if len(digits) <= 3:
        return sign + digits
    head, tail = digits[:-3], digits[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return sign + ",".join(parts + [tail])
