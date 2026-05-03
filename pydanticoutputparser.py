from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser , JsonOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id= "Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    temperature = 0.1,
)

model = ChatHuggingFace(llm = llm)

class person(BaseModel):
    name : str = Field(description = "name of the person")
    age : int = Field(ge = 18, le = 100, description = "age of the person should be between 18 and 100")
    skill : list[str] = Field(description = "list of skill of the person")
    city : str = Field(description="city of the person")

parser = PydanticOutputParser(pydantic_object=person)

template = PromptTemplate(
    template = "give me information a fictional person of {topic} \n {format_instruction} ",
    input_variables = ['topic'],
    partial_variables = {
        "format_instruction" : parser.get_format_instructions()
    }
)

chain = template | model | parser 
result = chain.invoke({"topic" : "Indian"})

print(result)
