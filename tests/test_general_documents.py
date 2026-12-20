"""Unseen, synthetic documents exercise the same general answer pipeline.

Fixtures are original test content, not private user documents.
"""
import io
import json
import re
import tempfile
import unittest
import zipfile
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
from pathlib import Path
from fastapi.testclient import TestClient
from rag.config import Settings
from rag.documents import chunk_pages, read_document
from rag.main import create_app
from rag.study import plan_answer

HEADERS={"X-Workspace-ID":"c"*64}


class GeneralDocumentTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory()
        self.client=TestClient(create_app(Settings(Path(self.directory.name)/"test.db")))

    def tearDown(self):
        self.client.close()
        self.directory.cleanup()

    def upload(self,name,content):
        if isinstance(content,str):
            content=content.encode()
        response=self.client.post("/api/documents",headers=HEADERS,files={"file":(name,content)})
        self.assertEqual(response.status_code,201,response.text)
        return response.json()["document"]["id"]

    def ask(self,question,ids=None,**kwargs):
        body={"question":question,**kwargs}
        if ids is not None: body["document_ids"]=ids
        response=self.client.post("/api/chat",headers=HEADERS,json=body)
        self.assertEqual(response.status_code,200,response.text)
        result=response.json()
        cited={int(x) for x in re.findall(r"\[(\d+)\]",result["answer"])}
        self.assertTrue(cited <= {s["id"] for s in result["sources"]})
        return result

    def test_new_markdown_multi_topic_and_multipart(self):
        file_id=self.upload("energy.md", """# Solar energy
## Definition
Solar energy is energy obtained from sunlight and converted to useful heat or electricity.
## Sources
Photovoltaic panels collect sunlight. Solar thermal collectors absorb sunlight as heat.
## Advantages
Solar energy reduces fuel consumption and supports distributed generation.
# Wind energy
## Definition
Wind energy is kinetic energy harvested from moving air.
## Sources
Wind turbines capture moving air over land or water.
## Advantages
Wind energy can use agricultural land between turbines.
""")
        r=self.ask("Define solar energy and explain its sources and advantages.",[file_id])
        self.assertEqual(r["strategy"],"aspect-search")
        self.assertIn("sunlight",r["answer"])
        self.assertIn("Photovoltaic panels",r["answer"])
        self.assertIn("reduces fuel",r["answer"])
        self.assertNotIn("Wind turbines",r["answer"])
        self.assertNotIn("agricultural land",r["answer"])
        self.assertIsNone(r["warning"])

    def test_new_plain_prose_without_headings(self):
        file_id=self.upload("space.txt","The Orion probe is a robotic space research platform. The Orion probe benefits include durable sensors and reduced energy use. The Orion probe is powered by solar panels.")
        r=self.ask("Define Orion probe and explain its benefits.",[file_id])
        self.assertIn("robotic",r["answer"])
        self.assertIn("durable sensors",r["answer"])

    def test_mixed_named_topics_on_unseen_document(self):
        file_id = self.upload("water.txt", "Water treatment is the removal of contaminants from water. Water treatment benefits include cleaner water and reduced exposure. Sedimentation is settling suspended particles using gravity. Filtration is removing particles by passing water through a filter.")
        result = self.ask("Define water treatment and explain its benefits, sedimentation, filtration and desalination.", [file_id])
        for expected in ("removal of contaminants", "cleaner water", "using gravity", "through a filter"):
            self.assertIn(expected, result["answer"])
        self.assertIn("Desalination", result["warning"])
        self.assertIn("Not found", result["answer"])

    def test_missing_facet_is_explicit(self):
        file_id=self.upload("rainwater.md","# Rainwater harvesting\n## Definition\nRainwater harvesting is collecting rain for later use.\n## Advantages\nRainwater harvesting reduces dependence on municipal water.")
        r=self.ask("Define rainwater harvesting and explain its advantages and disadvantages.",[file_id])
        self.assertIn("Not found",r["answer"])
        self.assertIn("Disadvantages",r["warning"])

    def test_unseen_academic_question_heading(self):
        file_id=self.upload("training.txt","1. Explain the role of a cache in distributed systems. Answer: A cache stores frequently requested information near its consumers. It reduces repeated requests and can reduce latency. Stale entries must be invalidated periodically.")
        r=self.ask("Explain the role of a cache in distributed systems.",[file_id])
        self.assertIn("frequently requested",r["answer"])
        self.assertIn("invalidated",r["answer"])
        self.assertEqual(r["strategy"],"question-heading")

    def test_selected_file_isolation_and_abstention(self):
        a=self.upload("agriculture.txt","Crop rotation is the practice of changing crops between planting seasons.")
        b=self.upload("robotics.txt","The Zephyr robot uses a lidar sensor for navigation.")
        r=self.ask("What sensor does the Zephyr robot use?",[a])
        self.assertEqual(r["mode"],"no-evidence")
        self.assertEqual(r["sources"],[])
        self.assertIn("lidar",self.ask("What sensor does the Zephyr robot use?",[b])["answer"])

    def test_docx_upload(self):
        buf=io.BytesIO()
        xml="""<?xml version="1.0" encoding="UTF-8"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
        <w:body><w:p><w:r><w:t>Acoustic foam is a porous material used to absorb sound waves.</w:t></w:r></w:p>
        <w:p><w:r><w:t>Acoustic foam reduces reflected noise in recording spaces.</w:t></w:r></w:p></w:body></w:document>"""
        with zipfile.ZipFile(buf,"w") as archive: archive.writestr("word/document.xml",xml)
        file_id=self.upload("acoustics.docx",buf.getvalue())
        r=self.ask("What is acoustic foam?",[file_id])
        self.assertIn("porous material",r["answer"])
        self.assertEqual(r["sources"][0]["name"],"acoustics.docx")

    def test_csv_upload_and_lookup(self):
        file_id=self.upload("towns.csv","town,population\nPineville,1200\nLakeview,2400\n")
        r=self.ask("What is the population of Pineville?",[file_id])
        self.assertIn("1200",r["answer"])
        self.assertNotIn("2400",r["answer"])

    def test_summary_draws_from_multiple_documents(self):
        one=self.upload("botany.txt","Photosynthesis is the biological process that converts light energy into chemical energy stored in sugars. Chlorophyll captures sunlight and enables plants to produce food using water and carbon dioxide.")
        two=self.upload("astronomy.txt","An eclipse occurs when an astronomical body moves into another body's shadow and blocks visible light. The Moon can obscure the Sun when positioned between Earth and the Sun.")
        r=self.ask("Summarize the selected documents",[one,two])
        self.assertEqual(r["strategy"],"extractive-overview")
        self.assertTrue({"botany.txt","astronomy.txt"} <= {s["name"] for s in r["sources"]})

    def test_malformed_docx_and_csv_are_rejected(self):
        for name,data in [("bad.docx",b"not zip"),("bad.csv",b"x,y\n1,2,3")]:
            self.assertEqual(self.client.post("/api/documents",headers=HEADERS,files={"file":(name,data)}).status_code,400)

    def test_comparison_across_unseen_documents(self):
        a=self.upload("supervised.txt","Supervised learning is a model training approach that uses labeled examples.")
        b=self.upload("unsupervised.txt","Unsupervised learning is a model training approach that uses unlabeled examples to identify patterns.")
        r=self.ask("Compare supervised and unsupervised learning.",[a,b])
        self.assertEqual(r["strategy"],"comparison-evidence")
        self.assertIn("labeled examples",r["answer"])
        self.assertIn("unlabeled examples",r["answer"])
        self.assertEqual(len({src["document_id"] for src in r["sources"]}),2)

    def test_followup_uses_new_facet_not_whole_old_question(self):
        file_id=self.upload("biogas.md","# Biogas\n## Definition\nBiogas is a combustible gas formed by anaerobic digestion of organic material.\n## Sources\nOrganic waste, manure and wastewater sludge are potential feedstocks.\n## Advantages\nBiogas enables energy recovery from waste streams.")
        first=self.ask("Define biogas and explain its sources and advantages.",[file_id])
        follow=self.ask("What are its sources?",[file_id],previous_topic=first["topic"])
        self.assertTrue(follow["followup"])
        self.assertIn("manure",follow["answer"])
        self.assertNotIn("energy recovery",follow["answer"])

    def test_new_pdf_across_page_boundaries(self):
        writer=PdfWriter()
        for lines in (
            ["Definition. A flow battery is an electrochemical storage system that circulates liquid electrolytes.",
             "Applications. Flow batteries can support renewable energy storage."],
            ["Advantages. Independent electrolyte tank volume enables flexible energy capacity.",
             "Disadvantages. Pumps and tanks add system complexity."]
        ):
            page=writer.add_blank_page(width=640,height=400)
            font=DictionaryObject({NameObject("/Type"):NameObject("/Font"),NameObject("/Subtype"):NameObject("/Type1"),NameObject("/BaseFont"):NameObject("/Helvetica")})
            page[NameObject("/Resources")]=DictionaryObject({NameObject("/Font"):DictionaryObject({NameObject("/F1"):writer._add_object(font)})})
            commands="BT /F1 11 Tf 20 350 Td "+ " 0 -16 Td ".join("("+line+") Tj" for line in lines)+" ET"
            stream=DecodedStreamObject();stream.set_data(commands.encode());page[NameObject("/Contents")]=writer._add_object(stream)
        buf=io.BytesIO();writer.write(buf)
        file_id=self.upload("energy-storage.pdf",buf.getvalue())
        r=self.ask("Define flow battery and explain its advantages and disadvantages.",[file_id])
        self.assertIn("electrochemical storage",r["answer"])
        self.assertIn("flexible energy capacity",r["answer"])
        self.assertIn("system complexity",r["answer"])
        self.assertEqual({src["page"] for src in r["sources"]},{1,2})

    def test_original_chunk_layout_preserved(self):
        data="Heading\n\nParagraph with multiple words.\n## Definition\nA new paragraph."
        chunks=chunk_pages([(None,data)])
        self.assertIn("## Definition\n",chunks[0]["text"])

    def test_wrapped_table_of_contents_is_not_answer_evidence(self):
        pages=[
            (1,"Topics include definition, sources, classification and\n characteristics.\nTable of contents\n 1. Overview and reference questions."),
            (2,"1. Define tidal power and explain its sources, classification and characteristics. Paper: Example. Source: Guide p. 2. Definition. Tidal power is energy derived from the movement of ocean tides. Sources. Tidal currents and tidal range provide energy. Classification. Tidal stream and barrage systems are common categories. Characteristics. Tidal power has predictable cycles and site-specific output.")
        ]
        chunks=[dict(c,id=i,document_id="unseen",name="unseen.pdf") for i,c in enumerate(chunk_pages(pages),1)]
        result=plan_answer("Define tidal power and explain its sources, classification and characteristics.",chunks)
        self.assertIsNone(result["warning"])
        self.assertIn("predictable cycles",result["answer"])
        self.assertNotIn("Table of contents",result["answer"])
        self.assertEqual({src["page"] for src in result["sources"]},{2})

    def test_legacy_flattened_chunks(self):
        text="Topic: quartz oscillator. Definition. A quartz oscillator is an electronic circuit that generates a stable timing signal. Applications. Quartz oscillators are used in digital clocks and radio equipment."
        chunks=[dict(c,id=i,document_id="legacy",name="legacy.txt") for i,c in enumerate(chunk_pages([(None,text)]),1)]
        plan=plan_answer("Define quartz oscillator and explain its applications.",chunks)
        self.assertIn("timing signal",plan["answer"])
        self.assertIn("digital clocks",plan["answer"])


if __name__ == "__main__":
    unittest.main()
