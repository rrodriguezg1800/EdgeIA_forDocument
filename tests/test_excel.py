"""Structural Excel parsing: tables, headers, totals, units, formulas."""
import pytest

from edgedoc.ingest.excel import (FormulaEvaluator, parse_csv, parse_excel, row_card, schema_card,
                                  tables_from_grid)


@pytest.fixture(scope="module")
def workbook(corpus):
    return parse_excel(corpus[2])


def table_named(workbook, sheet):
    return next(t for t in workbook.tables if t.sheet == sheet)


def test_finds_one_table_per_sheet(workbook):
    assert sorted(t.sheet for t in workbook.tables) == ["Horas", "Pagos", "Presupuesto"]


def test_title_header_and_types(workbook):
    table = table_named(workbook, "Presupuesto")
    assert table.title == "Presupuesto de proyectos 2024"
    assert [c.name for c in table.columns] == ["proyecto", "contrato", "cliente", "responsable",
                                               "presupuesto_usd", "ejecutado_usd", "avance"]
    assert [c.sqltype for c in table.columns] == ["TEXT"] * 4 + ["INTEGER", "INTEGER", "REAL"]
    assert table.columns[4].unit == "USD" and table.columns[6].unit == "%"
    assert table.cell_range == "A3:G9"


def test_total_row_is_kept_out_of_the_data(workbook):
    table = table_named(workbook, "Presupuesto")
    assert len(table.rows) == 5
    assert all(row[0] != "Total" for row in table.rows)
    assert sum(row[4] for row in table.rows) == 299500
    assert any("299500" in line for line in table.totals)
    # the note under the table is kept as its own text region, with its cell address
    assert any("impuestos" in text and locator == "Presupuesto!A11:A11" for _, locator, text in workbook.texts)


def test_formulas_without_cached_values_are_computed(workbook):
    table = table_named(workbook, "Presupuesto")
    progress = {row[0]: row[6] for row in table.rows}
    assert progress["Proyecto Alfa"] == pytest.approx(0.75)
    assert progress["Proyecto Delta"] == pytest.approx(0.2)
    assert any("Avance" in note and "=F4/E4" in note for note in table.formulas)
    assert any("calcularon localmente" in w for w in workbook.warnings)


def test_two_level_merged_header(workbook):
    table = table_named(workbook, "Horas")
    assert [c.header for c in table.columns] == ["Proyecto", "2024 > T3", "2024 > T4", "2025 > T1", "2025 > T2"]
    assert [c.name for c in table.columns][1] == "c_2024_t3"
    assert table.rows[0] == ["Proyecto Alfa", 310, 280, 120, 0]


def test_dates_become_iso_text(workbook):
    table = table_named(workbook, "Pagos")
    date_column = table.columns[0]
    assert date_column.semantic == "date"
    assert table.rows[0][0] == "2023-11-20"
    assert date_column.stats == {"min": "2023-11-20", "max": "2024-12-05"}


def test_cards_carry_units_and_provenance(workbook):
    table = table_named(workbook, "Presupuesto")
    card = schema_card(table, "proyectos_2024.xlsx")
    assert "suma 299500 USD" in card and "Responsable" in card
    text, locator = row_card(table, 0)
    assert "Presupuesto (USD) = 48000 USD" in text and "Avance = 75%" in text
    assert locator == "Presupuesto!A4:G4"


def test_formula_evaluator():
    grid = [[10, 20, None], [5, None, None], [None, None, None]]
    formulas = {(0, 2): "=A1+B1*2", (1, 1): "=SUM(A1:B1)/2", (1, 2): "=ROUND(C1/B2, 1)", (2, 0): "=VLOOKUP(A1,B:B,1)",
                (2, 1): '=IF(A1>5,"x","y")'}
    filled, failed = FormulaEvaluator(grid, formulas).fill_missing()
    assert grid[0][2] == 50 and grid[1][1] == 15 and grid[1][2] == pytest.approx(3.3)
    assert (filled, failed) == (3, 2) and grid[2][0] is None


def test_formula_evaluator_rejects_code():
    grid = [[None]]
    filled, failed = FormulaEvaluator(grid, {(0, 0): "=__import__('os').getcwd()"}).fill_missing()
    assert (filled, failed) == (0, 1) and grid[0][0] is None


def test_side_by_side_tables_and_named_total_company():
    grid = [
        ["Proveedor", "Monto", None, "Mes", "Horas"],
        ["Total Energy", 100, None, "Enero", 8],
        ["Acme", 50, None, "Febrero", 6],
        ["Total", 150, None, None, None],
    ]
    tables, _ = tables_from_grid("Hoja1", grid)
    assert len(tables) == 2
    left = tables[0]
    assert [row[0] for row in left.rows] == ["Total Energy", "Acme"]
    assert left.totals and "150" in left.totals[0]
    assert [row[0] for row in tables[1].rows] == ["Enero", "Febrero"]


def test_table_without_header_gets_generic_names():
    tables, _ = tables_from_grid("H", [[1, 2.5], [3, 4.5], [5, 6.5]])
    assert [c.name for c in tables[0].columns] == ["col_1", "col_2"]
    assert len(tables[0].rows) == 3


def test_csv_keeps_codes_with_leading_zeros(tmp_path):
    path = tmp_path / "clientes.csv"
    path.write_text("codigo;cliente;saldo\n00123;Minera Los Robles;1500.5\n00456;Banco del Litoral;-20\n",
                    encoding="utf-8")
    table = parse_csv(path).tables[0]
    assert table.rows[0] == ["00123", "Minera Los Robles", 1500.5]
    assert [c.sqltype for c in table.columns] == ["TEXT", "TEXT", "REAL"]
