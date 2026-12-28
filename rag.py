from vector_stores import VectorStoreService
from langchain_community.embeddings import DashScopeEmbeddings
import config_data as config
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough, RunnableLambda, RunnableWithMessageHistory
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from file_history_store import get_history

def print_prompt(full_prompt):
    print('='*20)
    print(full_prompt.to_string())
    print('='*20)
    return full_prompt

class RAGService(object):
    def __init__(self):
        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model=config.embedding_model_name)
        )

        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ('system', '以我提供的已知参考资料为主，简洁和专业的回答用户问题。参考资料：\n{context}。'),
                ('system', '并且我提供用户的对话历史记录如下：'),
                MessagesPlaceholder('history'),
                ('user', '请回答用户提问：{input}')
            ]
        )

        self.chat_model = ChatOpenAI(model=config.chat_model_name)

        self.chain = self.__get_chain()

    def __get_chain(self):
        """获取最终的执行链"""
        retriever = self.vector_service.get_retriever()

        def format_document(docs: list[Document]):
            if not docs:
                return '无相关参考资料'
            formatted_str = ''
            for doc in docs:
                formatted_str += f'文档片段：{doc.page_content}\n文档元数据：{doc.metadata}\n\n'
            return formatted_str

        chain = (
            {
                'input': RunnableLambda(lambda x: x['input']),
                'history': RunnableLambda(lambda x: x['history']),
                'context': RunnableLambda(lambda x: x['input']) | retriever | format_document
            }
            | self.prompt_template
            # | print_prompt
            | self.chat_model
            | StrOutputParser()
        )

        conversation_chain = RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key='input',
            history_messages_key='history',
        )

        return conversation_chain


if __name__ == '__main__':
    # session_id 配置
    session_config = {
        'configurable': {
            'session_id': 'user_001'
        }
    }
    res = RAGService().chain.invoke({'input':'你是什么模型'}, session_config)
    print(res)