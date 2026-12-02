from pydantic import BaseModel, Field

class Answer(BaseModel):
    answer: str = Field(
        description="The answer to the user's question based on the PDF."
    )

    context: list[str] = Field(
        description="The actual text chunks retrieved from the PDF."
    )
