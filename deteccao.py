import cv2 # OpenCV Captura o vídeo da câmera, exibe janelas e desenha as caixas e textos na imagem.
import pyttsx3 # Converte texto em fala (Text-To-Speech) sem precisar da internet.
from ultralytics import YOLO # Carrega e executa o modelo de detecção de objetos YOLOv8. Ele detecta coisas como pessoas, carros, cães, etc.
import time # Fornece acesso ao relógio do sistema — usamos para medir quanto tempo passou desde que um objeto foi visto pela última vez.

modelo = YOLO("yolov8n.pt") # Carrega o modelo YOLOv8 “nano” (yolov8n.pt), que é leve e rápido. Esse modelo já vem treinado para detectar 80 classes de objetos comuns (como pessoa, carro, gato...).
camera = cv2.VideoCapture(0) # Abre a câmera padrão (0). Se você tiver mais de uma câmera, pode tentar 1, 2, etc. Vai gerar os frames que o YOLO vai analisar.

engine = pyttsx3.init() # Inicializa o mecanismo de síntese de voz.
engine.setProperty("rate", 170) # Velocidade da fala (padrão é 200)
engine.setProperty("volume", 0.9) # Volume (0.0 a 1.0)

# Dicionário para traduzir o nome dos objetos do inglês (como o YOLO retorna) para português.
# Se o nome não estiver no dicionário, mostra o nome original em inglês.
nomes = {
    "person": "pessoa",
    "chair": "cadeira",
    "cell phone": "celular",
    "tv": "televisão",
    "dog": "cachorro",
    "cat": "gato",
    "car": "carro",
    "bicycle": "bicicleta",
    "bus": "ônibus",
    "bottle": "garrafa",
    "book": "livro",
    "cup": "copo",
    "laptop": "notebook",
    "keyboard": "teclado",
    "mouse": "mouse",
}

# Guarda quando o objeto foi visto pela última vez
ultimas_vistas = {}

# Tempo (s) para "esquecer" o objeto — ajuste conforme precisar
tempo_limite = 3.0

print("Iniciando detecção. Pressione 'q' para sair.")

while True: # Inicia o loop infinito — roda até o usuário apertar “q”.
    ret, frame = camera.read() # Captura um frame (imagem) da câmera.
    if not ret: # Se não conseguir (por erro ou câmera não disponível), sai do loop.
        break

    agora = time.time() # Pega o tempo atual em segundos (ex: 1696867200.4). Usamos isso para saber há quanto tempo o objeto foi visto.
    results = modelo(frame, verbose=False) # Passa o frame para o modelo YOLO fazer a detecção. O resultado é uma lista de objetos detectados.
    # results contém todas as detecções (objetos + posições + classes).
    # verbose=False só evita mensagens extras no terminal.

    # Conjunto dos objetos presentes neste frame
    objetos_no_frame = set()

    for r in results:
        for box in r.boxes: # Percorre todas as caixas de detecção (bounding boxes) geradas pelo YOLO.
            cls_id = int(box.cls[0]) # Pega o ID da classe detectada (por exemplo, 0 = person, 2 = car).
            nome_en = modelo.names[cls_id] # Traduz para o nome (usando modelo.names).
            nome_objeto = nomes.get(nome_en, nome_en) # Traduz para português se possível (senão usa o nome em inglês).

            x1, y1, x2, y2 = map(int, box.xyxy[0]) # Pega as coordenadas da caixa (x1, y1) canto superior esquerdo e (x2, y2) canto inferior direito.
            # Desenha a caixa e o nome do objeto na imagem
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2) # Desenha um retângulo verde ao redor do objeto.
            cv2.putText(frame, nome_objeto, (x1, y1 - 10), # Escreve o nome do objeto acima da caixa.
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2) # Fonte, tamanho, cor e espessura do texto.

            objetos_no_frame.add(nome_objeto) # Adiciona o nome do objeto ao conjunto de objetos vistos neste frame.

    # Checa quais devem ser anunciados: só anuncia se nunca visto antes
    # ou se a última vista foi há mais de tempo_limite segundos.
    a_anunciar = []
    for obj in objetos_no_frame:
        prev = ultimas_vistas.get(obj)  # tempo da última vista (antes de atualizar)
        if (prev is None) or ((agora - prev) > tempo_limite):
            a_anunciar.append(obj)
        # atualiza a última vista para agora (importante fazer depois da checagem)
        ultimas_vistas[obj] = agora
    ''' Para cada objeto detectado:
        Se nunca foi visto antes (prev is None)
        ou foi visto há mais de tempo_limite segundos,
        adiciona o nome em a_anunciar → ele será falado.
        Depois, atualiza o tempo de última vista.'''
    
    # Fala (agrupado por frame)
    if a_anunciar:
        for obj in a_anunciar:
            print(f"Detectado: {obj}") # Mostra no terminal quais objetos foram detectados.
            engine.say(f"{obj} detectado") # Adiciona a fala na fila do pyttsx3.
        engine.runAndWait() # engine.runAndWait() executa todas as falas acumuladas.

    # Remove objetos que não aparecem há muito tempo para evitar crescimento do dicionário. Isso mantém a memória curta e evita acúmulo de objetos antigos.
    for obj in list(ultimas_vistas.keys()):
        if (agora - ultimas_vistas[obj]) > tempo_limite and obj not in objetos_no_frame:
            del ultimas_vistas[obj]

    cv2.imshow("Objetos Detectados", frame) # Mostra o frame com as caixas desenhadas em uma janela chamada "Objetos Detectados".
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break # Espera 1 milissegundo e verifica se o usuário pressionou “q” para encerrar.


camera.release()
cv2.destroyAllWindows()
# Fecha a câmera e destrói todas as janelas abertas.
