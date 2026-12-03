from fastapi import Request, HTTPException

from config import API_TOKEN


# Verifica se o pedido tem o token correto, quando a autenticacao esta ativa.
# Lanca um erro 401 se o token estiver errado. E' chamada no inicio das rotas
# que precisam de proteccao.
def verify_token(request: Request):
    if API_TOKEN == "":
        return

    token_from_request = request.query_params.get("token", "")

    if token_from_request != API_TOKEN:
        raise HTTPException(status_code=401, detail="Token invalido")
