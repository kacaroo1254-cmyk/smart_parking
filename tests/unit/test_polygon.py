import pytest

from domain.geometry.polygon import (
    polygon_area,
    ccw,
    segments_intersect,
    has_self_intersection,
    is_convex_polygon
)


# ==========================================
# Polygon 면적 테스트
# ==========================================

@pytest.mark.parametrize(
    "polygon, expected",
    [
        # 직사각형
        (((0, 0), (4, 0), (4, 3), (0, 3)), 12.0),

        # 꼭짓점 순서 반전
        (((0, 3), (4, 3), (4, 0), (0, 0)), 12.0),

        # 삼각형
        (((0, 0), (1, 0), (0, 1)), 0.5),

        # 일직선
        (((0, 0), (1, 1), (2, 2)), 0.0),

        # 오목 다각형
        (((0, 0), (4, 0), (4, 4), (2, 2), (0, 4)), 12.0),
    ]
)
def test_polygon_area(polygon, expected):
    assert polygon_area(polygon) == pytest.approx(expected)


# ==========================================
# CCW 테스트
# ==========================================

@pytest.mark.parametrize(
    "a, b, c, expected",
    [
        ((0, 0), (4, 0), (2, 3), 12),
        ((0, 0), (4, 0), (2, -3), -12),
        ((0, 0), (4, 0), (2, 0), 0),
    ]
)
def test_ccw(a, b, c, expected):
    assert ccw(a, b, c) == expected


# ==========================================
# 선분 교차 테스트
# ==========================================

@pytest.mark.parametrize(
    "a, b, c, d, expected",
    [
        # 일반적인 교차
        ((0, 0), (4, 4), (0, 4), (4, 0), True),

        # 평행
        ((0, 0), (4, 0), (0, 2), (4, 2), False),

        # 끝점 공유
        ((0, 0), (4, 0), (4, 0), (4, 4), True),

        # 선분 중간에 접촉
        ((0, 0), (4, 0), (2, 0), (2, 4), True),

        # 일부 겹침
        ((0, 0), (4, 0), (2, 0), (6, 0), True),

        # 동일한 직선상에 있지만 분리
        ((0, 0), (4, 0), (5, 0), (8, 0), False),

        # 연장선에서만 교차
        ((0, 0), (4, 0), (5, -2), (5, 2), False),
    ]
)
def test_segments_intersect(a, b, c, d, expected):
    assert segments_intersect(a, b, c, d) is expected


# ==========================================
# Polygon 자기 교차 테스트
# ==========================================

@pytest.mark.parametrize(
    "polygon, expected",
    [
        # 정상 직사각형
        (((0, 0), (4, 0), (4, 4), (0, 4)), False),

        # 꼭짓점 순서 반전
        (((0, 4), (4, 4), (4, 0), (0, 0)), False),

        # 정상 삼각형
        (((0, 0), (4, 0), (2, 4)), False),

        # 정상 오목 다각형
        (((0, 0), (4, 0), (4, 4), (2, 2), (0, 4)), False),

        # 자기 교차
        (((0, 0), (6, 6), (0, 6), (4, 0)), True),

        # 다른 변에 접촉
        (((0, 0), (6, 0), (6, 6), (3, 0), (0, 6)), True),

        # 인접한 변의 겹침
        (((0, 0), (6, 0), (3, 0), (3, 4), (0, 4)), True),
    ]
)
def test_has_self_intersection(polygon, expected):
    assert has_self_intersection(polygon) is expected


# ==========================================
# 볼록 다각형 검증 테스트
# ==========================================

@pytest.mark.parametrize(
    "polygon, expected",
    [
        # 직사각형
        (((0, 0), (4, 0), (4, 4), (0, 4)), True),

        # 반대 방향의 꼭짓점 순서
        (((0, 4), (4, 4), (4, 0), (0, 0)), True),

        # 회전된 사각형
        (((2, 0), (4, 2), (2, 4), (0, 2)), True),

        # 삼각형
        (((0, 0), (4, 0), (2, 4)), True),

        # 오목 다각형
        (((0, 0), (4, 0), (4, 4), (2, 2), (0, 4)), False),

        # 자기 교차
        (((0, 0), (6, 6), (0, 6), (4, 0)), False),

        # 일직선
        (((0, 0), (2, 0), (4, 0)), False),

        # 꼭짓점 부족
        (((0, 0), (4, 0)), False),

        # 중복 꼭짓점
        (((0, 0), (4, 0), (4, 4), (0, 0)), False),

        # 동일 직선상에 불필요한 중간 꼭짓점
        (((0, 0), (2, 0), (4, 0), (4, 4), (0, 4)), False),
    ]
)
def test_is_convex_polygon(polygon, expected):
    assert is_convex_polygon(polygon) is expected