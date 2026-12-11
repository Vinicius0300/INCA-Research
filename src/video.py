import cv2 as cv


def get_frame_from_video(video_path: str, frame_number: int):
    """
    Retorna um frame específico de um vídeo .avi como imagem (numpy array).

    Parâmetros:
    ------------
    video_path : str
        Caminho completo do vídeo (.avi)
    frame_number : int
        Número do frame desejado (começando em 1)

    Retorna:
    ---------
    frame : np.ndarray
        Imagem correspondente ao frame solicitado (BGR)
        Retorna None se o frame não existir ou não puder ser lido.
    """
    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Não foi possível abrir o vídeo: {video_path}")

    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    if frame_number < 1 or frame_number > total_frames:
        cap.release()
        return None

    # OpenCV indexa frames a partir de 0 → precisamos subtrair 1
    cap.set(cv.CAP_PROP_POS_FRAMES, frame_number - 1)

    # Verificação de segurança: o OpenCV realmente parou onde pedimos?
    # Se não, faz o pulo manual (lento, mas preciso).
    if int(cap.get(cv.CAP_PROP_POS_FRAMES)) != frame_number - 1:
        cap.set(cv.CAP_PROP_POS_FRAMES, 0)
        for _ in range(frame_number - 1):
            cap.grab()

    success, frame = cap.read()
    cap.release()

    return frame if success else None
