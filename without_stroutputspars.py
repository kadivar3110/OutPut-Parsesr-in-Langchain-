from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id= "Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    temperature = 0.1,
)

model = ChatHuggingFace(llm = llm)

# 1 
templa = PromptTemplate(
    template = "expalin me brife about this {topic}",
    input_variables = ['topic']
)
templa2 = PromptTemplate(
    template = """
    generate 5 line of summary of this {text}
    """,
    input_variables = ['text']
)

respon = templa.invoke(
    {
        'topic' : "black hole"
    }
)   
respons = model.invoke(respon)
result = respons.content


final = templa2.invoke({
    "text" : result
}
)
finl = model.invoke(final)
print(finl.content)