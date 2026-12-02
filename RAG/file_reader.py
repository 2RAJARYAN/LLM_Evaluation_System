from pymupdf import open
import re
from pathlib import Path


def extract_paragraph(pdf_path:str|Path)->list[str]:
    doc=open(pdf_path)
    paragraphs=[]

    for page in doc:
        blocks=page.get_text("blocks") #get text in blocks

        #sort the blocks form top to bottom
        blocks=sorted(blocks,key=lambda b:(b[1],b[0]))

        for block in blocks:
            text=block[4]

            #replace line breaks inside a paragraph with spaces.
            text=re.sub(r"\r+"," ",text).strip()

            if text:
                paragraphs.append(text)

    return paragraphs


# print(extract_paragraph("..\\pdfs\\Penguins_ACL.pdf"))



