# Deteção acústica da vespa asiática (*Vespa velutina*) — porto MATLAB → Python

Tradução para Python do método de **Hall et al. (2025)**, *"Remote and automated
detection of Asian hornets… using spectral features of their hovering flight
sounds"* (Computers and Electronics in Agriculture 235, 110307), a partir do
repositório MATLAB `HThomasntu/hornet_TDB_MLA_matlab`.

A ideia central: a vespa, ao pairar ("hovering") à frente da colmeia, produz um
som cujo **espetro se expande e contrai de forma regular** (≈ 3–5 vezes por
segundo). A **2DFT** (transformada de Fourier bidimensional) mede exatamente
essa repetição. PCA + DFA (LDA) aprendem a separar vespa / abelha / fundo.

---

## 1. Instalação

```bash
python -m venv .venv && source .venv\Scripts\activate  
pip install -r requirements.txt
```

## 2. Obter os DADOS REAIS (Figshare)

Os áudios estão ligados ao paper. Descarrega-os e coloca-os numa pasta `audio/`.
DOIs (do "Data availability statement" do artigo):

- Gravações de treino/teste:
  `10.6084/m9.figshare.24975117`, `…24975174`, `…24975180`, `…24975195`, `…24975213`
- Gravações novas (teste cego): `10.6084/m9.figshare.24975219`, `…24975231`

Identifica cada `.wav` pela DATA no nome e mapeia para as letras A–E usadas no
código original (`read_sound_files.m` / `TDB.m`):

| Letra | Ficheiro                          | Troço usado | Classes que dele saem        |
|-------|-----------------------------------|-------------|------------------------------|
| A     | `15-12-22 B_with_sound_02.wav`    | 1.º 22:00   | vespa irregular, abelha      |
| B     | `15-12-22_with_sound_02.wav`      | 1.º 08:00   | abelha, fundo inverno        |
| C     | `13-10-22 shotgun.wav`            | 1.º 03:33   | vespa regular, fundo inverno |
| D     | `13-10-22 shotgun 2.wav`          | 1.º 01:50   | vespa regular                |
| E     | `16-05-23.wav`                    | 1.º 05:20   | abelha, fundo verão          |
| —     | `29-06-23.wav`                    | —           | gravação nova para testar    |

Depois edita o dicionário `FILES` no topo do `build_tdb.py` com os caminhos reais.
Se os nomes no Figshare forem diferentes, ajusta só os caminhos — as **marcas de
tempo** dentro do `build_tdb.py` são as anotações originais e não devem mudar.

## 3. Ordem de execução

```bash
python build_data.py                 # lê os .wav, extrai as 2DFTs -> tdb.npz
python pca_dfa.py                   # PCA + DFA -> dfa_model.npz + fig_pca_dfa.png
python masking.py                   # máscaras das 4 classes -> masks.npz
python detect.py "audio/29-06-23.wav"            # testa o ficheiro todo
python detect.py "audio/29-06-23.wav" --start 906 --end 915   # só um troço
```

´´´bash
python build_data.py     # cria tdb.npz
python pca_dfa.py        # cria dfa_model.npz
python masking.py        # cria masks.npz
python detect.py "audio/29-06-23.wav"
´´´

`detect.py` imprime quantos segundos foram classificados como vespa e desenha
o scatter com as máscaras (`fig_deteccao.png`).

---

## 4. Que ficheiro corresponde a quê

| Python          | MATLAB original                       | Faz                                        |
|-----------------|---------------------------------------|--------------------------------------------|
| `two_d_ft.py`   | `two_D_FT_Gaussian` (núcleo)          | forma de onda → espectrograma → 2DFT       |
| `build_tdb.py`  | `read_sound_files.m` + `TDB.m`        | extrai 2DFTs reais, normaliza, empilha     |
| `pca_dfa.py`    | `PCA_DFA.m` (inclui rotina `dfa`)     | PCA + DFA, imagens discriminantes, scores  |
| `masking.py`    | `masking.m`                           | nuvens por classe + polígonos (máscaras)   |
| `detect.py`     | `CCP.m` + `test_recordings.m`         | CCP janela-a-janela + ponto-em-polígono    |

Parâmetros (iguais ao original): `S_R=48000`, `MF=4`, `tr=0.04`, corte de
frequência linhas 4:60 (≈ 75–1475 Hz), extratos de 1 s.

## 5. Notas honestas sobre a tradução

Duas funções MATLAB **não estão no repositório público** (viviam numa pasta
privada `useful_matlab_function`), por isso foram **reconstruídas fielmente**:

1. **`two_D_FT_Gaussian`** — reconstruída a partir da Fig. 2 do paper e das
   restrições dos eixos no código público. As dimensões batem certo ao bit:
   2DFT cortada de 57×49, eixo de frequência 75–1475 Hz, repetição espectral
   0–50 Hz. A janela é Gaussiana (réplica de `gausswin`, α=2.5).

2. **`dfa`** (rotina de R. Goodacre) — reconstruída como **LDA clássica**
   (problema próprio Sw⁻¹·Sb) sobre os 9 primeiros PCs. Como a implementação
   exata não é pública, os **eixos DF podem aparecer rodados/espelhados/
   reescalados** face às figuras do paper — mas a *estrutura* de separação
   preserva-se, e como as máscaras são reconstruídas desta mesma projeção, a
   classificação é internamente consistente.

A envolvente das máscaras usa, por omissão, **casco convexo** (ConvexHull). O
MATLAB usa `boundary(x,y,0.1)` (casco côncavo); para fidelidade total instala
`alphashape` e põe `USE_ALPHA = True` no `masking.py`.

## 6. Próximos passos sugeridos (para a tua tese)

- Validar quantitativamente contra as Tabelas 1 e 2 do paper (períodos com/sem
  vespa) e calcular exatidão.
- Trocar a LDA reconstruída por `sklearn.discriminant_analysis.
  LinearDiscriminantAnalysis` e comparar.
- Mover o pré-processamento (2DFT) para tempo real no nó ESP32/Raspberry Pi.
