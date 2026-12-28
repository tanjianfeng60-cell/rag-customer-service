import os
import uuid
import streamlit as st

# 必须在导入 RAGService 前把 Streamlit Cloud 的 Secrets 同步到环境变量
for key in ('DASHSCOPE_API_KEY', 'OPENAI_API_KEY', 'OPENAI_API_BASE', 'OPENAI_BASE_URL'):
    if key not in os.environ:
        try:
            if key in st.secrets:
                os.environ[key] = st.secrets[key]
        except Exception:
            pass

from rag import RAGService

# 标题
st.title('智能客服')
st.divider()

if 'session_id' not in st.session_state:
    st.session_state['session_id'] = str(uuid.uuid4())

if 'message' not in st.session_state:
    st.session_state['message'] = [{'role': 'assistant', 'content': '你好，有什么可以帮助你？'}]

if 'rag' not in st.session_state:
    st.session_state['rag'] = RAGService()

for message in st.session_state['message']:
    st.chat_message(message['role']).write(message['content'])

prompt = st.chat_input()

if prompt:
    st.chat_message('user').write(prompt)
    st.session_state['message'].append({'role': 'user', 'content': prompt})

    session_config = {
        'configurable': {
            'session_id': st.session_state['session_id']
        }
    }

    with st.spinner('AI思考中。。。'):
        res_stream = st.session_state['rag'].chain.stream({'input': prompt}, session_config)
        full_reply = st.chat_message('assistant').write_stream(res_stream)
        st.session_state['message'].append({'role': 'assistant', 'content': full_reply})