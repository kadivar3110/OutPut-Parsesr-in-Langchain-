from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser , JsonOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id= "Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    temperature = 0.1,
)

model = ChatHuggingFace(llm = llm)
parser = JsonOutputParser()

temp = PromptTemplate(
    template= "give me 5 fact about the {topic} \n {format_instruction} ",
    input_variables = ['topic'],
    partial_variables= {
        "format_instruction": parser.get_format_instructions(),
    }
)
# 1. Direct invoke 

# prompt = temp.format()
# result = model.invoke(prompt)
# print(result.content) ## here return json need to parse it , because it is string format
# out = parser.parse(result.content)


# print(out) ## here return dict because we use JsonOutputParser()

# 2. using lang chain

chain = temp | model | parser

result2 = chain.invoke({'topic' : "black hole"})   
print(result2) ## here return dict because we use JsonOutputParser()
