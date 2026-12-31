"""Retries da Open-Meteo e degradação quando a meteorologia falha."""

from __future__ import annotations

import json
from unittest.mock import Mock

import requests

from previsao import dados
from previsao.dados import MeteoIndisponivel, OM_PREV_URL


class _Resp:
    def __init__(self, status: int, payload=None, headers=None, content: bytes | None = None):
        self.status_code = status
        self.headers = headers or {}
        if content is not None:
            self.content = content
        elif payload is None:
            self.content = b""
        else:
            self.content = json.dumps(payload).encode()
        self.text = self.content.decode() if self.content else ""

    def json(self):
        return json.loads(self.content)


def test_retry_apos_429_e_sucesso():
    ok = _Resp(200, {"hourly": {"time": []}})
    limitado = _Resp(
        429,
        {"error": True, "reason": "Minutely API request limit exceeded."},
        {"Retry-After": "2", "X-RateLimit-Remaining": "0.0"},
    )
    chamadas = {"n": 0}

    def fake_get(url, params=None, timeout=None):
        chamadas["n"] += 1
        return limitado if chamadas["n"] == 1 else ok

    esperas = []
    get_orig, sleep_orig = dados.SESSAO.get, dados.time.sleep
    dados.SESSAO.get = fake_get
    dados.time.sleep = lambda s: esperas.append(s)
    try:
        r = dados._get_meteo(OM_PREV_URL, {"forecast_days": 1})
    finally:
        dados.SESSAO.get = get_orig
        dados.time.sleep = sleep_orig
    assert r is ok
    assert chamadas["n"] == 2
    assert esperas == [2.0]


def test_429_limite_diario_nao_espera_o_retry_after_longo():
    limitado = _Resp(
        429,
        {"error": True, "reason": "Daily API request limit exceeded. Please try again tomorrow."},
        {"Retry-After": "57771", "X-RateLimit-Remaining": "0.0"},
    )
    esperas = []
    get_orig, sleep_orig = dados.SESSAO.get, dados.time.sleep
    dados.SESSAO.get = lambda *a, **k: limitado
    dados.time.sleep = lambda s: esperas.append(s)
    try:
        try:
            dados._get_meteo(OM_PREV_URL, {"forecast_days": 9, "past_days": 7})
        except MeteoIndisponivel as exc:
            assert "HTTP 429" in str(exc)
        else:
            raise AssertionError("devia falhar com limite diário")
    finally:
        dados.SESSAO.get = get_orig
        dados.time.sleep = sleep_orig
    assert esperas == []


def test_timeout_regista_erro_e_esgota_tentativas():
    get_orig, sleep_orig = dados.SESSAO.get, dados.time.sleep
    dados.SESSAO.get = Mock(side_effect=requests.Timeout("timed out"))
    dados.time.sleep = lambda s: None
    try:
        try:
            dados._get_meteo(OM_PREV_URL, {"forecast_days": 1}, tentativas=3)
        except MeteoIndisponivel as exc:
            assert "Timeout" in str(exc)
        else:
            raise AssertionError("devia falhar após timeouts")
    finally:
        dados.SESSAO.get = get_orig
        dados.time.sleep = sleep_orig


def test_main_mantem_previsao_publicada_se_open_meteo_falha():
    import run

    previsao = run.RAIZ / "docs/previsao.json"
    metricas = run.RAIZ / "docs/metricas.json"
    antes_prev = previsao.read_bytes()
    antes_met = metricas.read_bytes()

    orig_precos = run.dados.atualizar_precos
    orig_hist = run.dados.atualizar_meteo_hist
    run.dados.atualizar_precos = lambda *a, **k: None

    def falha(*a, **k):
        raise MeteoIndisponivel("Open-Meteo indisponível: HTTP 429")

    run.dados.atualizar_meteo_hist = falha
    try:
        run.main()
    finally:
        run.dados.atualizar_precos = orig_precos
        run.dados.atualizar_meteo_hist = orig_hist

    assert previsao.read_bytes() == antes_prev
    assert metricas.read_bytes() == antes_met
