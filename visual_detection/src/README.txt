Teste local do modelo YOLO11 (best.pt) do vespCV
=================================================

Conteudo desta pasta:
- test_model.py           -> script standalone para testar o modelo
- config_test.yaml        -> configuracao minima (caminho do modelo, limiar, classes)
- models/.../best.pt      -> pesos do modelo, copiados do repositorio vespCV/vespcv
- test_images/            -> coloca aqui as tuas imagens de teste (.jpg, .jpeg, .png)
- test_results/           -> onde vao ficar as imagens anotadas depois de correres o script

Como correr:
1. pip install ultralytics opencv-python pyyaml
2. Coloca algumas imagens em test_images/
3. python test_model.py
4. Ve as imagens anotadas em test_results/ e as detecoes impressas na consola

O repositorio original (vespCV/vespcv) esta licenciado sob GPLv3.
