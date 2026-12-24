"""Synthetic corpus for demos, tests and the sample gold set.

Three files that reference each other the way real project files do: a service
contract (Word), an information-security policy (PDF) and a project workbook
(Excel). All names and figures are invented. The Excel formulas are written
without cached values on purpose, to exercise the formula evaluator.

    python -m evaluation.sample_corpus [output_dir]
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

PROJECTS = [
    # project, contract, client, owner, budget, executed
    ("Proyecto Alfa", "CT-2024-017", "Minera Los Robles S.A.", "Lucía Paredes", 48000, 36000),
    ("Proyecto Beta", "CT-2024-021", "Banco del Litoral", "Diego Salazar", 125000, 50000),
    ("Proyecto Gamma", "CT-2023-009", "Agroexportadora Valle Verde", "Marta Quispe", 32000, 32000),
    ("Proyecto Delta", "CT-2024-033", "Clínica San Gabriel", "Diego Salazar", 76500, 15300),
    ("Proyecto Épsilon", "CT-2025-002", "Municipalidad de Puerto Azul", "Lucía Paredes", 18000, 0),
]
PAYMENTS = [
    ("2023-11-20", "CT-2023-009", "Proyecto Gamma", "Primer pago", 16000, "Pagado"),
    ("2024-02-20", "CT-2023-009", "Proyecto Gamma", "Pago final", 16000, "Pagado"),
    ("2024-03-15", "CT-2024-017", "Proyecto Alfa", "Pago trimestral 1", 12000, "Pagado"),
    ("2024-04-30", "CT-2024-021", "Proyecto Beta", "Hito de diseño", 25000, "Pagado"),
    ("2024-06-14", "CT-2024-017", "Proyecto Alfa", "Pago trimestral 2", 12000, "Pagado"),
    ("2024-08-30", "CT-2024-021", "Proyecto Beta", "Hito de desarrollo", 25000, "Pagado"),
    ("2024-09-13", "CT-2024-017", "Proyecto Alfa", "Pago trimestral 3", 12000, "Pagado"),
    ("2024-10-05", "CT-2024-033", "Proyecto Delta", "Anticipo", 15300, "Pagado"),
    ("2024-12-05", "CT-2024-033", "Proyecto Delta", "Segundo pago", 15300, "Pendiente"),
]
HOURS = [("Proyecto Alfa", 310, 280, 120, 0), ("Proyecto Beta", 540, 610, 480, 300),
         ("Proyecto Delta", 0, 190, 260, 240)]


def make_workbook(path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font

    wb = Workbook()
    ws = wb.active
    ws.title = "Presupuesto"
    ws["A1"] = "Presupuesto de proyectos 2024"
    ws.merge_cells("A1:G1")
    ws["A1"].font = Font(bold=True, size=14)
    headers = ["Proyecto", "Contrato", "Cliente", "Responsable", "Presupuesto (USD)", "Ejecutado (USD)", "Avance"]
    for col, text in enumerate(headers, 1):
        ws.cell(row=3, column=col, value=text).font = Font(bold=True)
    for offset, (project, contract, client, owner, budget, executed) in enumerate(PROJECTS):
        row = 4 + offset
        for col, value in enumerate((project, contract, client, owner, budget, executed), 1):
            ws.cell(row=row, column=col, value=value)
        ws.cell(row=row, column=7, value=f"=F{row}/E{row}").number_format = "0%"
        for col in (5, 6):
            ws.cell(row=row, column=col).number_format = "[$USD] #,##0.00"
    last = 3 + len(PROJECTS)
    ws.cell(row=last + 1, column=1, value="Total").font = Font(bold=True)
    for col, letter in ((5, "E"), (6, "F")):
        cell = ws.cell(row=last + 1, column=col, value=f"=SUM({letter}4:{letter}{last})")
        cell.number_format = "[$USD] #,##0.00"
    ws.cell(row=last + 3, column=1, value="Nota: los montos no incluyen impuestos y se revisan cada trimestre.")

    pagos = wb.create_sheet("Pagos")
    for col, text in enumerate(["Fecha", "Contrato", "Proyecto", "Concepto", "Monto (USD)", "Estado"], 1):
        pagos.cell(row=1, column=col, value=text).font = Font(bold=True)
    for offset, (date, contract, project, concept, amount, status) in enumerate(PAYMENTS):
        row = 2 + offset
        pagos.cell(row=row, column=1, value=dt.date.fromisoformat(date)).number_format = "yyyy-mm-dd"
        for col, value in enumerate((contract, project, concept, amount, status), 2):
            pagos.cell(row=row, column=col, value=value)
        pagos.cell(row=row, column=5).number_format = "[$USD] #,##0.00"

    horas = wb.create_sheet("Horas")
    horas["A1"] = "Proyecto"
    horas.merge_cells("A1:A2")
    horas["B1"], horas["D1"] = "2024", "2025"
    horas.merge_cells("B1:C1")
    horas.merge_cells("D1:E1")
    for col, text in zip("BCDE", ("T3", "T4", "T1", "T2")):
        horas[f"{col}2"] = text
    for cell in ("A1", "B1", "D1"):
        horas[cell].alignment = Alignment(horizontal="center")
    for offset, values in enumerate(HOURS):
        for col, value in enumerate(values, 1):
            horas.cell(row=3 + offset, column=col, value=value)
    wb.save(str(path))


def make_contract(path: Path) -> None:
    import docx

    doc = docx.Document()
    doc.add_heading("CONTRATO DE PRESTACIÓN DE SERVICIOS N.º CT-2024-017", level=0)
    doc.add_paragraph(
        "Conste por el presente documento el contrato de prestación de servicios que celebran, de una parte, "
        "Consultora Andina S.A.C., en adelante EL PROVEEDOR, y de la otra parte Minera Los Robles S.A., en adelante "
        "EL CLIENTE, para la ejecución del Proyecto Alfa, en los términos y condiciones siguientes.")
    clauses = [
        ("CLÁUSULA PRIMERA: OBJETO",
         ["EL PROVEEDOR se obliga a implementar un sistema de gestión documental para el área legal de EL CLIENTE, "
          "que incluye el levantamiento de procesos, la configuración de la plataforma y la capacitación de los "
          "usuarios finales.",
          "La gerente del proyecto designada por EL PROVEEDOR es Lucía Paredes, quien será el único canal formal de "
          "comunicación entre las partes."]),
        ("CLÁUSULA SEGUNDA: PLAZO",
         ["El plazo de ejecución es de doce (12) meses contados desde el 1 de febrero de 2024. El plazo solo podrá "
          "ampliarse mediante adenda firmada por ambas partes."]),
        ("CLÁUSULA TERCERA: PRECIO Y FORMA DE PAGO",
         ["El precio total del servicio asciende a USD 48,000 (cuarenta y ocho mil dólares americanos), sin incluir "
          "impuestos. El precio se pagará en cuatro (4) pagos trimestrales de USD 12,000 cada uno, dentro de los "
          "quince días siguientes a la conformidad del entregable correspondiente."]),
        ("CLÁUSULA CUARTA: PENALIDADES",
         ["En caso de retraso injustificado en la entrega de cualquier entregable, EL PROVEEDOR pagará una penalidad "
          "equivalente al 0.5% del precio total por cada día calendario de retraso, hasta un tope máximo del 10% del "
          "precio total. Alcanzado el tope, EL CLIENTE podrá resolver el contrato."]),
        ("CLÁUSULA QUINTA: CONFIDENCIALIDAD",
         ["Toda la información que EL CLIENTE entregue a EL PROVEEDOR tiene carácter confidencial. La obligación de "
          "confidencialidad se mantendrá vigente durante cinco (5) años contados desde la terminación del contrato, "
          "cualquiera sea su causa."]),
        ("CLÁUSULA SEXTA: RESOLUCIÓN",
         ["Cualquiera de las partes podrá resolver el contrato sin expresión de causa mediante comunicación escrita "
          "cursada con treinta (30) días calendario de anticipación."]),
    ]
    for title, paragraphs in clauses:
        doc.add_heading(title, level=2)
        for text in paragraphs:
            doc.add_paragraph(text)
    doc.add_heading("ANEXO 1: ENTREGABLES", level=2)
    table = doc.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    for cell, text in zip(table.rows[0].cells, ("Entregable", "Descripción", "Fecha límite")):
        cell.text = text
    for row in (("E1", "Diagnóstico de procesos", "30 de abril de 2024"),
                ("E2", "Plataforma configurada", "31 de julio de 2024"),
                ("E3", "Migración de expedientes", "31 de octubre de 2024"),
                ("E4", "Capacitación y cierre", "31 de enero de 2025")):
        for cell, text in zip(table.add_row().cells, row):
            cell.text = text
    doc.save(str(path))


def make_policy(path: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    body, h1, title = styles["BodyText"], styles["Heading2"], styles["Title"]
    story = [Paragraph("POLÍTICA DE SEGURIDAD DE LA INFORMACIÓN", title), Spacer(1, 12)]

    def section(heading: str, *paragraphs: str) -> None:
        story.append(Paragraph(heading, h1))
        for text in paragraphs:
            story.append(Paragraph(text, body))
            story.append(Spacer(1, 6))

    section("1. Objetivo",
            "Esta política establece las reglas que todo el personal de Consultora Andina S.A.C. debe cumplir para "
            "proteger la información propia y la de sus clientes durante la ejecución de los proyectos.")
    section("2. Clasificación de la información",
            "Toda la información se clasifica en uno de cuatro niveles. El responsable de cada proyecto asigna el "
            "nivel al iniciar el servicio y lo revisa cada seis meses.")
    levels = Table(
        [["Nivel", "Descripción", "Ejemplo"],
         ["Pública", "Puede difundirse sin restricciones", "Folletos comerciales"],
         ["Interna", "Uso exclusivo del personal", "Manuales de procedimiento"],
         ["Confidencial", "Acceso limitado al equipo del proyecto", "Contratos y propuestas"],
         ["Restringida", "Acceso nominal y registrado", "Datos financieros de clientes"]],
        colWidths=[80, 210, 170])
    levels.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.6, colors.black),
                                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]))
    story += [levels, Spacer(1, 10)]
    section("3. Retención de documentos",
            "Los contratos y sus adendas se conservan durante siete (7) años contados desde su terminación. Los "
            "registros contables se conservan durante diez (10) años. Vencido el plazo, los documentos se destruyen "
            "de forma segura y se deja constancia en acta.")
    story.append(PageBreak())
    section("4. Gestión de incidentes",
            "Todo incidente de seguridad, real o sospechado, debe reportarse al Oficial de Seguridad de la "
            "Información en un plazo máximo de 24 horas desde su detección, por el canal interno de incidentes.",
            "El Oficial de Seguridad clasifica el incidente y, si involucra información de un cliente, lo notifica "
            "al cliente afectado dentro de las 72 horas siguientes.")
    section("5. Dispositivos y trabajo remoto",
            "Los equipos portátiles deben tener cifrado de disco completo y bloqueo automático a los cinco minutos "
            "de inactividad. Está prohibido almacenar información Restringida en servicios de nube pública o en "
            "dispositivos personales.")
    section("6. Proyectos con información restringida",
            "El Proyecto Beta, ejecutado para el Banco del Litoral, maneja información clasificada como Restringida. "
            "Su equipo debe usar autenticación de dos factores y trabajar únicamente en equipos sin conexión a "
            "redes públicas.",
            "El Proyecto Alfa maneja información clasificada como Confidencial, de acuerdo con el contrato "
            "CT-2024-017.")
    SimpleDocTemplate(str(path), pagesize=A4, title="Política de seguridad de la información").build(story)


def build_corpus(out_dir: Path, overwrite: bool = False) -> list[Path]:
    """Create the three files. Existing files are kept, so their hashes (and the index) stay stable."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [out_dir / "contrato_servicios_CT-2024-017.docx", out_dir / "politica_seguridad_informacion.pdf",
             out_dir / "proyectos_2024.xlsx"]
    if not overwrite and all(f.is_file() for f in files):
        return files
    make_contract(files[0])
    make_policy(files[1])
    make_workbook(files[2])
    return files


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "EdgeDocReview" / "sample_docs"
    for created in build_corpus(target):
        print(created)
