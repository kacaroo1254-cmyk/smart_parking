Point = tuple[int, int]
Polygon = tuple[Point, ...]


def polygon_area(polygon: Polygon) -> float:
    """신발끈 공식을 이용하여 다각형의 면적을 계산한다."""

    area = 0

    for i in range(len(polygon)):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % len(polygon)]

        area += x1 * y2 - x2 * y1

    return abs(area) / 2.0


def ccw(a: Point, b: Point, c: Point) -> int:
    """세 점의 방향을 계산한다."""

    return (
        (b[0] - a[0]) * (c[1] - a[1])
        - (b[1] - a[1]) * (c[0] - a[0])
    )


def _on_segment(a: Point, b: Point, p: Point) -> bool:
    """점 p가 선분 a-b 위에 있는지 확인한다."""

    return (
        ccw(a, b, p) == 0
        and min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
    )


def segments_intersect(
    a: Point,
    b: Point,
    c: Point,
    d: Point
) -> bool:
    """선분 a-b와 c-d의 교차 여부를 확인한다."""

    d1 = ccw(a, b, c)
    d2 = ccw(a, b, d)
    d3 = ccw(c, d, a)
    d4 = ccw(c, d, b)

    if d1 * d2 < 0 and d3 * d4 < 0:
        return True

    return (
        _on_segment(a, b, c)
        or _on_segment(a, b, d)
        or _on_segment(c, d, a)
        or _on_segment(c, d, b)
    )


def has_self_intersection(polygon: Polygon) -> bool:
    """다각형의 자기 교차 여부를 확인한다."""

    n = len(polygon)

    for i in range(n):
        a = polygon[i]
        b = polygon[(i + 1) % n]

        for j in range(i + 1, n):
            c = polygon[j]
            d = polygon[(j + 1) % n]

            # 인접한 변은 공유 꼭짓점 이외의 겹침만 검사
            if b == c:
                if _on_segment(a, b, d) or _on_segment(c, d, a):
                    return True
                continue

            if a == d:
                if _on_segment(a, b, c) or _on_segment(c, d, b):
                    return True
                continue

            if segments_intersect(a, b, c, d):
                return True

    return False


def is_convex_polygon(polygon: Polygon) -> bool:
    """엄격한 볼록 다각형인지 확인한다."""

    n = len(polygon)

    if n < 3:
        return False

    if len(set(polygon)) != n:
        return False

    if has_self_intersection(polygon):
        return False

    direction = 0

    for i in range(n):
        a = polygon[i]
        b = polygon[(i + 1) % n]
        c = polygon[(i + 2) % n]

        cross = ccw(a, b, c)

        if cross == 0:
            return False

        if direction == 0:
            direction = cross

        elif direction * cross < 0:
            return False

    return True