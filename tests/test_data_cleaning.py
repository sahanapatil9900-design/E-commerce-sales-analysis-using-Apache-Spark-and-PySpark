"""Each test gives the cleaning step a few rows whose correct result is easy to see."""
from src.data_cleaning import audit, clean

SALE = ("1001", "20001", "MUG", 5, "3/1/2011 10:00", 2.0, "C1")


def kept(make_raw, *rows):
    return clean(make_raw(list(rows))).sales.orderBy("InvoiceNo").collect()


def test_normal_sale_is_kept_with_its_revenue(make_raw):
    row, = kept(make_raw, SALE)
    assert (row.Revenue, row.Month, row.Hour, row.Weekday) == (10.0, "2011-03", 10, "Tue")


def test_exact_duplicate_is_removed(make_raw):
    assert len(kept(make_raw, SALE, SALE)) == 1


def test_postage_free_items_and_adjustments_are_removed(make_raw):
    rows = kept(make_raw, SALE,
                ("1002", "POST", "POSTAGE", 1, "3/1/2011 10:00", 18.0, "C1"),
                ("1003", "20002", "FREE GIFT", 1, "3/1/2011 10:00", 0.0, "C1"),
                ("1004", "20003", "DAMAGED", -4, "3/1/2011 10:00", 1.0, None),
                ("A1005", "20004", "ADJUSTMENT", 1, "3/1/2011 10:00", 9.0, None))
    assert [r.InvoiceNo for r in rows] == ["1001"]


def test_cancelled_sale_is_removed_together_with_its_cancellation(make_raw):
    cancel = ("C1002", "20001", "MUG", -5, "3/1/2011 10:12", 2.0, "C1")
    assert kept(make_raw, SALE, cancel) == []


def test_one_cancellation_removes_only_one_of_two_equal_sales(make_raw):
    second = ("1002", "20001", "MUG", 5, "3/2/2011 10:00", 2.0, "C1")
    cancel = ("C1003", "20001", "MUG", -5, "3/3/2011 10:00", 2.0, "C1")
    assert len(kept(make_raw, SALE, second, cancel)) == 1


def test_sale_after_the_cancellation_is_kept(make_raw):
    earlier_cancel = ("C1000", "20001", "MUG", -5, "2/1/2011 10:00", 2.0, "C1")
    assert len(kept(make_raw, SALE, earlier_cancel)) == 1


def test_cancellation_by_another_customer_or_quantity_does_not_match(make_raw):
    other_customer = ("C1002", "20001", "MUG", -5, "3/2/2011 10:00", 2.0, "C2")
    part_return = ("C1003", "20001", "MUG", -2, "3/2/2011 10:00", 2.0, "C1")
    assert len(kept(make_raw, SALE, other_customer, part_return)) == 1


def test_stock_codes_are_tidied_and_the_most_common_name_wins(make_raw):
    rows = kept(make_raw,
                ("1", "20001a", "Mug", 1, "3/1/2011 10:00", 2.0, "C1"),
                ("2", "20001A", "RED MUG", 1, "3/1/2011 11:00", 2.0, "C1"),
                ("3", "20001A ", "RED MUG", 1, "3/1/2011 12:00", 2.0, "C1"))
    assert {(r.StockCode, r.Product) for r in rows} == {("20001A", "RED MUG")}


def test_audit_counts_the_problems(make_raw):
    result = audit(make_raw([
        SALE,
        ("C1002", "20001", None, -5, "3/1/2011 10:12", 2.0, "C1"),
        ("1003", "20002", "PLATE", 1, "3/1/2011 10:00", 0.0, None)]))
    assert result["rows"] == 3
    assert result["missing_customer"] == 1
    assert result["missing_description"] == 1
    assert result["cancelled_lines"] == 1
    assert result["non_positive_price"] == 1
    assert result["bad_dates"] == 0
