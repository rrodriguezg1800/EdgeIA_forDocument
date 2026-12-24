"""Generate the mock test documents: one PDF, one Word contract and one Excel budget.

The three files describe the same invented programme and reference each other
(contract number, budget line, people), so questions can only be answered by
combining formats. The PDF has long sections on purpose: they exercise the
600-token chunks and the 100-token overlap. Every name and figure is invented.

    python scripts/make_test_documents.py [output_dir]      # default: Test_Documents/mock

Files that already exist are kept unless --overwrite is given.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "Test_Documents" / "mock"
NAMES = ("mock_informe_avance_T2_2025.pdf", "mock_contrato_CS-2025-031.docx", "mock_presupuesto_financiero_2025.xlsx")

BUDGET = [
    # line, concept, cost centre, contract, owner, approved, spent
    ("5.1", "Infraestructura de servidores", "TI-Infraestructura", "CS-2025-018", "Ramiro Estévez", 2400000, 1920000),
    ("5.2", "Plataforma de expediente clínico electrónico", "TI-Aplicaciones", "CS-2025-031", "Valeria Montiel",
     1850000, 925000),
    ("5.3", "Licencias de ciberseguridad", "TI-Seguridad", "CS-2025-044", "Ramiro Estévez", 780000, 780000),
    ("5.4", "Capacitación del personal clínico", "Recursos Humanos", "CS-2025-052", "Paola Rentería", 420000, 105000),
    ("5.5", "Renovación de equipos de imagenología", "Operaciones Clínicas", "CS-2025-007", "Héctor Zamudio",
     3600000, 1440000),
    ("5.6", "Mantenimiento de red hospitalaria", "TI-Infraestructura", "CS-2025-060", "Ramiro Estévez", 510000, 204000),
]
PAYMENTS = [
    ("2025-01-31", "CS-2025-018", "Anticipo de servidores", 960000, "Pagado"),
    ("2025-02-14", "CS-2025-031", "Hito 1: Arranque y diseño", 462500, "Pagado"),
    ("2025-03-10", "CS-2025-044", "Licencia anual", 780000, "Pagado"),
    ("2025-03-28", "CS-2025-007", "Anticipo de equipos", 1440000, "Pagado"),
    ("2025-04-30", "CS-2025-018", "Entrega de servidores", 960000, "Pagado"),
    ("2025-05-15", "CS-2025-060", "Mantenimiento primer semestre", 204000, "Pagado"),
    ("2025-06-11", "CS-2025-031", "Hito 2: Configuración de la plataforma", 462500, "Pagado"),
    ("2025-06-20", "CS-2025-052", "Primer módulo de capacitación", 105000, "Pagado"),
    ("2025-09-15", "CS-2025-031", "Hito 3: Migración de expedientes", 462500, "Pendiente"),
    ("2025-12-12", "CS-2025-031", "Hito 4: Puesta en producción", 462500, "Pendiente"),
]


def make_budget(path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Font

    money = '[$MXN] #,##0.00'
    wb = Workbook()
    ws = wb.active
    ws.title = "Presupuesto 2025"
    ws["A1"] = "Presupuesto financiero 2025 — Programa de Modernización Digital"
    ws.merge_cells("A1:I1")
    ws["A1"].font = Font(bold=True, size=14)
    headers = ["Partida", "Concepto", "Centro de costo", "Contrato", "Responsable", "Presupuesto aprobado (MXN)",
               "Ejercido (MXN)", "Disponible (MXN)", "Porcentaje ejercido"]
    for col, text in enumerate(headers, 1):
        ws.cell(row=3, column=col, value=text).font = Font(bold=True)
    for offset, record in enumerate(BUDGET):
        row = 4 + offset
        for col, value in enumerate(record, 1):
            ws.cell(row=row, column=col, value=value)
        ws.cell(row=row, column=8, value=f"=F{row}-G{row}")  # formulas are saved without cached values
        ws.cell(row=row, column=9, value=f"=G{row}/F{row}").number_format = "0%"
        for col in (6, 7, 8):
            ws.cell(row=row, column=col).number_format = money
    last = 3 + len(BUDGET)
    ws.cell(row=last + 1, column=1, value="Total").font = Font(bold=True)
    for col, letter in ((6, "F"), (7, "G"), (8, "H")):
        ws.cell(row=last + 1, column=col, value=f"=SUM({letter}4:{letter}{last})").number_format = money
    ws.cell(row=last + 3, column=1,
            value="Nota: cifras en pesos mexicanos, sin IVA. El presupuesto fue aprobado por el Comité de Finanzas "
                  "el 12 de diciembre de 2024.")
    for column, width in zip("ABCDEFGHI", (9, 44, 22, 14, 18, 26, 18, 18, 20)):
        ws.column_dimensions[column].width = width

    pagos = wb.create_sheet("Pagos 2025")
    for col, text in enumerate(["Fecha", "Contrato", "Concepto del pago", "Monto (MXN)", "Estado"], 1):
        pagos.cell(row=1, column=col, value=text).font = Font(bold=True)
    for offset, (date, contract, concept, amount, status) in enumerate(PAYMENTS):
        row = 2 + offset
        pagos.cell(row=row, column=1, value=dt.date.fromisoformat(date)).number_format = "yyyy-mm-dd"
        for col, value in enumerate((contract, concept, amount, status), 2):
            pagos.cell(row=row, column=col, value=value)
        pagos.cell(row=row, column=4).number_format = money
    for column, width in zip("ABCDE", (12, 14, 42, 18, 12)):
        pagos.column_dimensions[column].width = width
    wb.save(str(path))


def make_contract(path: Path) -> None:
    import docx

    doc = docx.Document()
    doc.add_heading("CONTRATO DE PRESTACIÓN DE SERVICIOS CS-2025-031", level=0)
    doc.add_paragraph(
        "Contrato de prestación de servicios que celebran, por una parte, Grupo Hospitalario Altamira, en adelante "
        "EL CLIENTE, y por la otra Soluciones Nimbus S.A. de C.V., en adelante EL PROVEEDOR, para la implantación de "
        "la plataforma de expediente clínico electrónico del Programa de Modernización Digital 2025.")
    clauses = [
        ("CLÁUSULA PRIMERA: OBJETO",
         ["EL PROVEEDOR se obliga a diseñar, configurar y poner en producción la plataforma de expediente clínico "
          "electrónico en los hospitales de EL CLIENTE, incluida la migración de los expedientes existentes y la "
          "capacitación del personal clínico que la utilizará."]),
        ("CLÁUSULA SEGUNDA: PRECIO Y FORMA DE PAGO",
         ["El precio total del servicio es de MXN 1,850,000 (un millón ochocientos cincuenta mil pesos mexicanos), "
          "sin incluir el impuesto al valor agregado. El precio se cubrirá con cargo a la partida presupuestal 5.2, "
          "«Plataforma de expediente clínico electrónico», del presupuesto financiero 2025 de EL CLIENTE.",
          "El precio se pagará en cuatro (4) hitos de MXN 462,500 cada uno: arranque y diseño, configuración de la "
          "plataforma, migración de expedientes y puesta en producción. Cada pago se realizará dentro de los diez "
          "días hábiles siguientes a la aceptación por escrito del hito correspondiente."]),
        ("CLÁUSULA TERCERA: PLAZO",
         ["El servicio inicia el 3 de febrero de 2025 y concluye el 12 de diciembre de 2025. Las fechas "
          "comprometidas de entrega son: hito 1, 14 de febrero de 2025; hito 2, 30 de mayo de 2025; hito 3, 15 de "
          "septiembre de 2025; hito 4, 12 de diciembre de 2025."]),
        ("CLÁUSULA CUARTA: PENALIZACIONES",
         ["Por cada día natural de retraso en la entrega de un hito, EL PROVEEDOR pagará una penalización equivalente "
          "al 0.4% del importe de ese hito. La suma de las penalizaciones no podrá exceder el 8% del precio total "
          "del contrato.",
          "Si el retraso de un hito supera los treinta (30) días naturales, EL CLIENTE podrá rescindir el contrato "
          "sin responsabilidad alguna y exigir la devolución de los anticipos no devengados."]),
        ("CLÁUSULA QUINTA: CONFIDENCIALIDAD Y DATOS CLÍNICOS",
         ["Los expedientes clínicos y cualquier dato personal de pacientes son información confidencial. EL PROVEEDOR "
          "no podrá copiarlos fuera de las instalaciones de EL CLIENTE ni tratarlos en servicios de nube pública. "
          "La obligación de confidencialidad subsiste durante siete (7) años después de terminado el contrato.",
          "Toda vulneración de datos deberá notificarse al administrador del contrato en un máximo de 48 horas."]),
        ("CLÁUSULA SEXTA: ADMINISTRACIÓN DEL CONTRATO",
         ["EL CLIENTE designa como administradora del contrato a Valeria Montiel, responsable de la partida "
          "presupuestal 5.2, quien validará cada hito antes de autorizar su pago."]),
    ]
    for title, paragraphs in clauses:
        doc.add_heading(title, level=2)
        for text in paragraphs:
            doc.add_paragraph(text)
    doc.save(str(path))


REPORT = [
    ("1. Resumen ejecutivo", [
        "Este informe presenta el avance del Programa de Modernización Digital 2025 del Grupo Hospitalario Altamira "
        "al cierre del segundo trimestre, con corte al 30 de junio de 2025. El programa agrupa seis frentes de "
        "trabajo financiados con el presupuesto financiero 2025 y supervisados por la Oficina de Proyectos.",
        "En términos generales el programa avanza conforme al plan. El frente con mayor atención de la dirección es "
        "la plataforma de expediente clínico electrónico, contratada con Soluciones Nimbus S.A. de C.V. mediante el "
        "contrato CS-2025-031, porque de ella dependen la migración de los expedientes y la capacitación del "
        "personal clínico. Los frentes de infraestructura y de ciberseguridad se encuentran al día.",
    ]),
    ("2. Avance de la plataforma de expediente clínico electrónico", [
        "El contrato CS-2025-031 se ejecuta en cuatro hitos. El hito 1, arranque y diseño, se entregó el 14 de "
        "febrero de 2025, en la fecha comprometida, y fue aceptado sin observaciones por la administradora del "
        "contrato. Durante ese hito se levantaron los procesos de admisión, consulta externa, hospitalización y "
        "urgencias en los tres hospitales del grupo, y se acordó el modelo de datos del expediente.",
        "El hito 2, configuración de la plataforma, se entregó el 11 de junio de 2025. La fecha comprometida era el "
        "30 de mayo de 2025, por lo que la entrega se realizó con 12 días naturales de retraso. El proveedor "
        "atribuyó el retraso a la integración con el sistema de laboratorio, cuyo fabricante entregó tarde las "
        "especificaciones de la interfaz. La Oficina de Proyectos considera que esa causa no exime al proveedor, "
        "porque la integración formaba parte del alcance desde la firma del contrato.",
        "Con la aceptación del hito 2 el avance físico del contrato es de 50%, que coincide con el avance "
        "financiero: se han pagado dos de los cuatro hitos. La plataforma quedó configurada con los catálogos de "
        "diagnósticos, medicamentos y estudios, con los perfiles de acceso por tipo de usuario y con las plantillas "
        "de nota médica de las doce especialidades de mayor demanda.",
        "El hito 3 corresponde a la migración de expedientes. Se migrarán 184,000 expedientes desde el sistema "
        "anterior, en tres oleadas: primero los expedientes activos de los últimos dos años, después los de "
        "pacientes crónicos y al final el archivo histórico. Antes de la migración general se hará una prueba "
        "piloto en el Hospital Altamira Norte durante el mes de agosto, con una muestra de 5,000 expedientes y "
        "validación cruzada por parte del área de archivo clínico.",
        "En paralelo se prepara la capacitación. Se capacitará a 320 personas, entre médicos, personal de enfermería "
        "y personal administrativo, en grupos de veinte participantes. La capacitación se financia con una partida "
        "distinta del presupuesto y se coordinará con Recursos Humanos para no afectar los turnos de atención.",
        "La calidad de los datos de origen es el principal factor de incertidumbre del hito 3. En la revisión "
        "preliminar se encontró que cerca del 6% de los expedientes tiene identificadores duplicados o incompletos. "
        "El proveedor propuso una rutina de depuración previa, que deberá ser validada por el área de archivo "
        "clínico antes de ejecutarse sobre los datos reales.",
        "En materia de interoperabilidad, la plataforma intercambia información con el sistema de laboratorio, con "
        "el sistema de imagenología y con la farmacia hospitalaria. Las interfaces de laboratorio y de farmacia ya "
        "operan en el ambiente de pruebas. La interfaz de imagenología depende de la renovación de equipos, que "
        "corresponde a otro contrato del programa, de modo que su liberación se programó para noviembre.",
        "La seguridad de la información se revisó junto con el área de ciberseguridad. Todos los accesos a la "
        "plataforma quedan registrados en una bitácora que se conserva durante cinco años, y el acceso a los "
        "expedientes de pacientes con diagnósticos sensibles exige una autorización adicional del jefe de servicio. "
        "Las copias de respaldo se cifran y se almacenan únicamente en el centro de datos del grupo.",
        "El proveedor mantiene en sitio un equipo de nueve consultores. La administradora del contrato sostiene una "
        "reunión de seguimiento cada semana y el comité directivo del programa revisa el avance una vez al mes. "
        "En el trimestre se registraron 41 solicitudes de cambio, de las cuales 33 fueron atendidas, 6 siguen en "
        "análisis y 2 fueron rechazadas por quedar fuera del alcance contratado.",
        "Para el tercer trimestre se espera concluir la prueba piloto en agosto, iniciar la migración general en "
        "septiembre y entregar el hito 3 en la fecha comprometida. La puesta en producción en los tres hospitales, "
        "que corresponde al hito 4, se mantiene prevista para diciembre, siempre que la migración no presente "
        "nuevos retrasos.",
    ]),
    ("3. Infraestructura y ciberseguridad", [
        "El contrato CS-2025-018, de infraestructura de servidores, registra un avance de 80%. Los servidores del "
        "centro de datos principal fueron instalados y probados en abril; queda pendiente el sitio de respaldo, "
        "previsto para el tercer trimestre.",
        "Las licencias de ciberseguridad del contrato CS-2025-044 se adquirieron en marzo y están desplegadas en "
        "todos los equipos del grupo, por lo que ese frente se considera concluido. El mantenimiento de la red "
        "hospitalaria opera con normalidad y sin incidentes relevantes durante el trimestre.",
    ]),
    ("4. Riesgos y recomendaciones", [
        "El riesgo principal del programa es un nuevo retraso en la migración de expedientes, que desplazaría la "
        "puesta en producción más allá de diciembre. Para reducirlo se recomienda exigir al proveedor un plan de "
        "migración detallado antes del 15 de julio y condicionar el inicio de la migración general al resultado "
        "de la prueba piloto.",
        "Respecto del retraso de 12 días en el hito 2, se recomienda aplicar la penalización prevista en la cláusula "
        "cuarta del contrato CS-2025-031 y descontarla del pago del hito 3. También se recomienda no autorizar el "
        "pago del hito 3 hasta contar con la validación escrita del área de archivo clínico.",
    ]),
]


def make_report(path: Path) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    story = [Paragraph("INFORME DE AVANCE TRIMESTRAL", styles["Title"]),
             Paragraph("Programa de Modernización Digital 2025 — segundo trimestre", styles["Heading3"]),
             Spacer(1, 10)]
    for heading, paragraphs in REPORT:
        story.append(Paragraph(heading, styles["Heading2"]))
        for text in paragraphs:
            story += [Paragraph(text, styles["BodyText"]), Spacer(1, 6)]
    SimpleDocTemplate(str(path), pagesize=A4, title="Informe de avance trimestral T2 2025").build(story)


def build(out_dir: Path = DEFAULT_DIR, overwrite: bool = False) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [out_dir / name for name in NAMES]
    for target, make in zip(files, (make_report, make_contract, make_budget)):
        if overwrite or not target.is_file():
            make(target)
    return files


if __name__ == "__main__":
    arguments = [a for a in sys.argv[1:] if a != "--overwrite"]
    for created in build(Path(arguments[0]) if arguments else DEFAULT_DIR, overwrite="--overwrite" in sys.argv):
        print(created)
