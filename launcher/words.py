#!/usr/bin/env python3
"""What Darkroom Backend says, in the languages it speaks besides English and Chinese.

darkroom_backend.py says everything through say(english, chinese): those two are written
where they are said, and the other languages are looked up here by the English. A
sentence this file does not have is said in English, so nothing breaks when one is
added or reworded there and not yet here; to find those,

    python launcher/words.py

lists every sentence of darkroom_backend.py that a language lacks, every one whose
{names} differ from the English, and every one here that is no longer said. The workflow
runs it.

LANGUAGES is what the window offers, each under its own name. Names of things on screen
that are not ours to translate (Tailscale's Log in, Preferences, Run unattended, Funnel)
stay as they are.
"""
import ast
import re
import sys
from pathlib import Path

LANGUAGES = (("en", "English"), ("zh", "简体中文"), ("zh-TW", "繁體中文"), ("ja", "日本語"), ("ko", "한국어"),
             ("es", "Español"), ("fr", "Français"), ("de", "Deutsch"), ("pt", "Português"), ("ru", "Русский"))
ORDER = ("zh-TW", "ja", "ko", "es", "fr", "de", "pt", "ru")  # the order of each row below

_SAID = {
    # ---- the sidebar and the names of the pages
    "Home": ("總覽", "ホーム", "홈", "Inicio", "Accueil", "Start", "Início", "Главная"),
    "Pair a headset": ("配對頭戴裝置", "ヘッドセットをペアリング", "헤드셋 페어링", "Vincular un visor", "Associer un casque",
                       "Headset koppeln", "Parear um headset", "Привязать гарнитуру"),
    "Tailscale setup": ("Tailscale 設定教學", "Tailscale のセットアップ", "Tailscale 설정", "Configurar Tailscale",
                        "Configuration de Tailscale", "Tailscale einrichten", "Configurar o Tailscale", "Настройка Tailscale"),
    "Log": ("記錄", "ログ", "로그", "Registro", "Journal", "Protokoll", "Registro", "Журнал"),
    "Settings": ("設定", "設定", "설정", "Ajustes", "Paramètres", "Einstellungen", "Configurações", "Настройки"),
    "Welcome": ("歡迎", "ようこそ", "환영합니다", "Te damos la bienvenida", "Bienvenue", "Willkommen", "Boas-vindas",
                "Добро пожаловать"),

    # ---- home
    "Getting ready": ("正在準備", "準備中", "준비 중", "Preparando", "Préparation", "Vorbereitung", "Preparando", "Подготовка"),
    "Making the environment: the log has each step.": (
        "正在準備執行環境,每一步都記在記錄裡。", "環境を作成しています:各手順はログにあります。",
        "환경을 만드는 중입니다. 각 단계는 로그에 있습니다.", "Creando el entorno: cada paso está en el registro.",
        "Création de l'environnement : chaque étape figure dans le journal.",
        "Die Umgebung wird erstellt: Jeder Schritt steht im Protokoll.", "Criando o ambiente: cada passo está no registro.",
        "Создаётся окружение: каждый шаг записан в журнале."),
    "See the log": ("查看記錄", "ログを見る", "로그 보기", "Ver el registro", "Voir le journal", "Protokoll ansehen",
                    "Ver o registro", "Открыть журнал"),
    "Something is in the way": ("出了點問題", "問題が発生しました", "문제가 생겼습니다", "Algo lo impide", "Quelque chose bloque",
                                "Etwas steht im Weg", "Algo está impedindo", "Что-то мешает"),
    "Starting the servers": ("正在啟動伺服器", "サーバーを起動しています", "서버 시작 중", "Iniciando los servidores",
                             "Démarrage des serveurs", "Die Server werden gestartet", "Iniciando os servidores", "Запуск серверов"),
    "not started yet": ("尚未啟動", "未起動", "아직 시작되지 않음", "aún no iniciados", "pas encore démarrés",
                        "noch nicht gestartet", "ainda não iniciados", "ещё не запущены"),
    "One step left: a public address": (
        "還差一步:公開位址", "あと一歩:公開アドレス", "한 단계 남음: 공개 주소", "Falta un paso: una dirección pública",
        "Plus qu'une étape : une adresse publique", "Noch ein Schritt: eine öffentliche Adresse",
        "Falta um passo: um endereço público", "Остался один шаг: публичный адрес"),
    "Loading a scan": ("正在載入掃描", "スキャンを読み込み中", "스캔을 불러오는 중", "Cargando un escaneo", "Chargement d'un scan",
                       "Ein Scan wird geladen", "Carregando um escaneamento", "Загружается скан"),
    "Training a scene": ("正在訓練場景", "シーンを学習中", "장면 학습 중", "Entrenando una escena", "Entraînement d'une scène",
                         "Eine Szene wird trainiert", "Treinando uma cena", "Обучается сцена"),
    "A scene has been trained": ("一個場景已訓練完成", "シーンの学習が完了しました", "장면 학습 완료", "Se ha entrenado una escena",
                                 "Une scène a été entraînée", "Eine Szene wurde trainiert", "Uma cena foi treinada", "Сцена обучена"),
    "Ready for a headset": ("可以連接頭戴裝置了", "ヘッドセットを接続できます", "헤드셋 연결 준비 완료", "Listo para un visor",
                            "Prêt pour un casque", "Bereit für ein Headset", "Pronto para um headset",
                            "Готово к подключению гарнитуры"),
    "Reached from outside at {address}": (
        "已可從外部連線:{address}", "外部から到達可能:{address}", "외부에서 연결됨: {address}", "Accesible desde fuera en {address}",
        "Joignable de l'extérieur à {address}", "Von außen erreichbar unter {address}", "Acessível de fora em {address}",
        "Доступен извне по адресу {address}"),
    "Open the dashboard": ("開啟面板", "ダッシュボードを開く", "대시보드 열기", "Abrir el panel", "Ouvrir le tableau de bord",
                           "Dashboard öffnen", "Abrir o painel", "Открыть панель"),
    "Status": ("狀態", "状態", "상태", "Estado", "État", "Status", "Status", "Состояние"),
    "Graphics card": ("顯示卡", "グラフィックカード", "그래픽 카드", "Tarjeta gráfica", "Carte graphique", "Grafikkarte",
                      "Placa de vídeo", "Видеокарта"),
    "Environment": ("執行環境", "環境", "환경", "Entorno", "Environnement", "Umgebung", "Ambiente", "Окружение"),
    "Servers": ("伺服器", "サーバー", "서버", "Servidores", "Serveurs", "Server", "Servidores", "Серверы"),
    "Public address": ("公開位址", "公開アドレス", "공개 주소", "Dirección pública", "Adresse publique", "Öffentliche Adresse",
                       "Endereço público", "Публичный адрес"),
    "looking...": ("偵測中…", "検出中…", "찾는 중…", "buscando…", "recherche…", "wird gesucht…", "procurando…", "поиск…"),
    "not chosen yet where it goes": (
        "尚未選擇安裝位置", "インストール先が未選択です", "설치 위치를 아직 선택하지 않았습니다", "aún no se ha elegido dónde va",
        "emplacement pas encore choisi", "Speicherort noch nicht gewählt", "ainda não foi escolhido onde fica",
        "место ещё не выбрано"),
    "being made: see the log": ("正在準備,進度見記錄", "作成中:ログを参照", "만드는 중: 로그 참조", "creándose: consulta el registro",
                                "en cours de création : voir le journal", "wird erstellt: siehe Protokoll",
                                "sendo criado: veja o registro", "создаётся: см. журнал"),
    "ready": ("已就緒", "準備完了", "준비됨", "listo", "prêt", "bereit", "pronto", "готово"),
    "running, waiting for a scan": (
        "執行中,等待掃描", "実行中、スキャン待ち", "실행 중, 스캔 대기", "en marcha, esperando un escaneo",
        "en marche, en attente d'un scan", "läuft, wartet auf einen Scan", "em execução, aguardando um escaneamento",
        "работают, ожидают скан"),
    "running: a scan is being loaded": (
        "執行中:正在載入掃描", "実行中:スキャンを読み込み中", "실행 중: 스캔을 불러오는 중", "en marcha: se está cargando un escaneo",
        "en marche : chargement d'un scan", "läuft: Ein Scan wird geladen", "em execução: carregando um escaneamento",
        "работают: загружается скан"),
    "running: training a scene": (
        "執行中:正在訓練場景", "実行中:シーンを学習中", "실행 중: 장면 학습 중", "en marcha: entrenando una escena",
        "en marche : entraînement d'une scène", "läuft: Eine Szene wird trainiert", "em execução: treinando uma cena",
        "работают: обучается сцена"),
    "running: a scene has been trained": (
        "執行中:一個場景已訓練完成", "実行中:シーンの学習が完了", "실행 중: 장면 학습 완료", "en marcha: se ha entrenado una escena",
        "en marche : une scène a été entraînée", "läuft: Eine Szene wurde trainiert", "em execução: uma cena foi treinada",
        "работают: сцена обучена"),
    "running": ("執行中", "実行中", "실행 중", "en marcha", "en marche", "läuft", "em execução", "работают"),
    "{address}  (reached from outside)": (
        "{address}  (已可從外部連線)", "{address}  (外部から到達可能)", "{address}  (외부에서 연결됨)",
        "{address}  (accesible desde fuera)", "{address}  (joignable de l'extérieur)", "{address}  (von außen erreichbar)",
        "{address}  (acessível de fora)", "{address}  (доступен извне)"),
    "Tailscale is not installed: see the setup": (
        "尚未安裝 Tailscale,請見設定教學", "Tailscale がインストールされていません:セットアップを参照",
        "Tailscale이 설치되지 않았습니다: 설정 안내 참조", "Tailscale no está instalado: consulta la configuración",
        "Tailscale n'est pas installé : voir la configuration", "Tailscale ist nicht installiert: siehe Einrichtung",
        "O Tailscale não está instalado: veja a configuração", "Tailscale не установлен: см. настройку"),
    "Tailscale is not signed in: see the setup": (
        "Tailscale 尚未登入,請見設定教學", "Tailscale にサインインしていません:セットアップを参照",
        "Tailscale에 로그인하지 않았습니다: 설정 안내 참조", "No has iniciado sesión en Tailscale: consulta la configuración",
        "Tailscale n'est pas connecté : voir la configuration", "Tailscale ist nicht angemeldet: siehe Einrichtung",
        "O Tailscale não está conectado: veja a configuração", "Вход в Tailscale не выполнен: см. настройку"),
    "Funnel is not on yet: see the setup": (
        "Funnel 尚未開啟,請見設定教學", "Funnel がまだ有効ではありません:セットアップを参照",
        "Funnel이 아직 켜지지 않았습니다: 설정 안내 참조", "Funnel aún no está activado: consulta la configuración",
        "Funnel n'est pas encore activé : voir la configuration", "Funnel ist noch nicht eingeschaltet: siehe Einrichtung",
        "O Funnel ainda não está ativado: veja a configuração", "Funnel ещё не включён: см. настройку"),
    "checking...": ("檢查中…", "確認中…", "확인 중…", "comprobando…", "vérification…", "wird geprüft…", "verificando…", "проверка…"),
    "starting (the first start takes a minute)": (
        "正在啟動(第一次約需一分鐘)", "起動中(初回は 1 分ほどかかります)", "시작 중(처음에는 1분 정도 걸립니다)",
        "iniciando (la primera vez tarda un minuto)", "démarrage (le premier prend une minute)",
        "wird gestartet (der erste Start dauert eine Minute)", "iniciando (a primeira vez leva um minuto)",
        "запуск (первый запуск занимает минуту)"),
    "stopped": ("已停止", "停止", "중지됨", "detenidos", "arrêtés", "gestoppt", "parados", "остановлены"),
    "the address answers, but refuses the access token": (
        "位址有回應,但拒絕了存取權杖", "アドレスは応答しますが、アクセストークンを拒否しています", "주소가 응답하지만 액세스 토큰을 거부합니다",
        "la dirección responde, pero rechaza el token de acceso", "l'adresse répond, mais refuse le jeton d'accès",
        "die Adresse antwortet, lehnt aber das Zugriffstoken ab", "o endereço responde, mas recusa o token de acesso",
        "адрес отвечает, но отклоняет токен доступа"),
    "not reached from outside yet": (
        "還無法從外部連線", "まだ外部から到達できません", "아직 외부에서 연결되지 않음", "aún no accesible desde fuera",
        "pas encore joignable de l'extérieur", "von außen noch nicht erreichbar", "ainda não acessível de fora",
        "пока недоступен извне"),
    "The dashboard could not be opened: the servers do not answer.": (
        "無法開啟面板:伺服器沒有回應。", "ダッシュボードを開けませんでした:サーバーが応答しません。",
        "대시보드를 열 수 없습니다: 서버가 응답하지 않습니다.", "No se pudo abrir el panel: los servidores no responden.",
        "Impossible d'ouvrir le tableau de bord : les serveurs ne répondent pas.",
        "Das Dashboard konnte nicht geöffnet werden: Die Server antworten nicht.",
        "Não foi possível abrir o painel: os servidores não respondem.", "Не удалось открыть панель: серверы не отвечают."),

    # ---- pairing
    "Look at this code through the headset": (
        "戴上頭戴裝置,看這個 QR 碼", "ヘッドセット越しにこのコードを見てください", "헤드셋을 쓰고 이 코드를 보세요",
        "Mira este código a través del visor", "Regardez ce code à travers le casque",
        "Sehen Sie diesen Code durch das Headset an", "Olhe para este código pelo headset",
        "Посмотрите на этот код через гарнитуру"),
    "The code holds this computer's access token: do not post a picture of it.": (
        "QR 碼裡有這台電腦的存取權杖:不要把它的照片發到網路上。",
        "このコードにはこのコンピューターのアクセストークンが含まれています:写真を公開しないでください。",
        "이 코드에는 이 컴퓨터의 액세스 토큰이 들어 있습니다. 사진을 게시하지 마세요.",
        "El código contiene el token de acceso de este equipo: no publiques una foto suya.",
        "Le code contient le jeton d'accès de cet ordinateur : n'en publiez pas de photo.",
        "Der Code enthält das Zugriffstoken dieses Computers: Veröffentlichen Sie kein Foto davon.",
        "O código contém o token de acesso deste computador: não publique uma foto dele.",
        "Код содержит токен доступа этого компьютера: не публикуйте его фотографию."),
    "The code could not be drawn": ("QR 碼畫不出來", "コードを描画できませんでした", "코드를 그릴 수 없습니다",
                                    "No se pudo dibujar el código", "Le code n'a pas pu être dessiné",
                                    "Der Code konnte nicht gezeichnet werden", "Não foi possível desenhar o código",
                                    "Не удалось нарисовать код"),
    "No code to show yet": ("目前還沒有 QR 碼", "表示できるコードはまだありません", "아직 표시할 코드가 없습니다",
                            "Aún no hay código que mostrar", "Pas encore de code à afficher", "Noch kein Code vorhanden",
                            "Ainda não há código para mostrar", "Пока нет кода для показа"),
    "The code holds the address a headset reaches this computer at. The servers are not running yet.": (
        "QR 碼裡是頭戴裝置用來連到這台電腦的位址。伺服器還沒有執行起來。",
        "コードには、ヘッドセットがこのコンピューターに接続するためのアドレスが入ります。サーバーはまだ動いていません。",
        "코드에는 헤드셋이 이 컴퓨터에 연결하는 주소가 들어 있습니다. 서버가 아직 실행되지 않았습니다.",
        "El código contiene la dirección con la que un visor llega a este equipo. Los servidores aún no están en marcha.",
        "Le code contient l'adresse par laquelle un casque atteint cet ordinateur. Les serveurs ne sont pas encore en marche.",
        "Der Code enthält die Adresse, unter der ein Headset diesen Computer erreicht. Die Server laufen noch nicht.",
        "O código contém o endereço pelo qual um headset chega a este computador. Os servidores ainda não estão em execução.",
        "Код содержит адрес, по которому гарнитура подключается к этому компьютеру. Серверы ещё не запущены."),
    "The code holds the address a headset reaches this computer at, and there is none yet: {why}.": (
        "QR 碼裡是頭戴裝置用來連到這台電腦的位址,而現在還沒有這個位址:{why}。",
        "コードには、ヘッドセットがこのコンピューターに接続するためのアドレスが入りますが、まだありません:{why}。",
        "코드에는 헤드셋이 이 컴퓨터에 연결하는 주소가 들어가는데, 아직 주소가 없습니다: {why}.",
        "El código contiene la dirección con la que un visor llega a este equipo, y aún no hay ninguna: {why}.",
        "Le code contient l'adresse par laquelle un casque atteint cet ordinateur, et il n'y en a pas encore : {why}.",
        "Der Code enthält die Adresse, unter der ein Headset diesen Computer erreicht, und es gibt noch keine: {why}.",
        "O código contém o endereço pelo qual um headset chega a este computador, e ainda não há nenhum: {why}.",
        "Код содержит адрес, по которому гарнитура подключается к этому компьютеру, а его пока нет: {why}."),

    # ---- the Tailscale setup
    "Install Tailscale on this computer.": (
        "在這台電腦上安裝 Tailscale。", "このコンピューターに Tailscale をインストールします。", "이 컴퓨터에 Tailscale을 설치합니다.",
        "Instala Tailscale en este equipo.", "Installez Tailscale sur cet ordinateur.",
        "Installieren Sie Tailscale auf diesem Computer.", "Instale o Tailscale neste computador.",
        "Установите Tailscale на этот компьютер."),
    "Open the download page": ("開啟下載頁面", "ダウンロードページを開く", "다운로드 페이지 열기", "Abrir la página de descarga",
                               "Ouvrir la page de téléchargement", "Download-Seite öffnen", "Abrir a página de download",
                               "Открыть страницу загрузки"),
    "Sign in: click the Tailscale icon near the clock and choose Log in. Any account works (Google, Microsoft, "
    "GitHub...). Then, in its menu under Preferences, tick \"Run unattended\", so that it stays connected when nobody "
    "is signed in to Windows.": (
        "登入:點選工作列時鐘旁的 Tailscale 圖示,選擇 Log in。任何帳號都可以(Google、Microsoft、GitHub 等)。"
        "然後在它的選單 Preferences 裡勾選「Run unattended」,這樣沒人登入 Windows 時它也保持連線。",
        "サインイン:時計の近くにある Tailscale アイコンをクリックし、Log in を選びます。どのアカウントでも構いません"
        "(Google、Microsoft、GitHub など)。次に、メニューの Preferences で「Run unattended」にチェックを入れると、"
        "誰も Windows にサインインしていなくても接続が保たれます。",
        "로그인: 시계 근처의 Tailscale 아이콘을 클릭하고 Log in을 선택합니다. 어떤 계정이든 됩니다(Google, Microsoft, GitHub 등). "
        "그런 다음 메뉴의 Preferences에서 \"Run unattended\"를 선택하면 Windows에 아무도 로그인하지 않아도 연결이 유지됩니다.",
        "Inicia sesión: haz clic en el icono de Tailscale junto al reloj y elige Log in. Sirve cualquier cuenta (Google, "
        "Microsoft, GitHub...). Después, en su menú, en Preferences, marca \"Run unattended\" para que siga conectado "
        "cuando nadie haya iniciado sesión en Windows.",
        "Connectez-vous : cliquez sur l'icône Tailscale près de l'horloge et choisissez Log in. N'importe quel compte "
        "convient (Google, Microsoft, GitHub...). Ensuite, dans son menu, sous Preferences, cochez « Run unattended » "
        "pour qu'il reste connecté quand personne n'a ouvert de session Windows.",
        "Anmelden: Klicken Sie auf das Tailscale-Symbol neben der Uhr und wählen Sie Log in. Jedes Konto funktioniert "
        "(Google, Microsoft, GitHub ...). Aktivieren Sie dann im Menü unter Preferences „Run unattended“, damit die "
        "Verbindung bestehen bleibt, wenn niemand bei Windows angemeldet ist.",
        "Entre: clique no ícone do Tailscale perto do relógio e escolha Log in. Qualquer conta serve (Google, Microsoft, "
        "GitHub...). Depois, no menu, em Preferences, marque \"Run unattended\" para que ele continue conectado quando "
        "ninguém estiver conectado ao Windows.",
        "Войдите: нажмите значок Tailscale рядом с часами и выберите Log in. Подойдёт любая учётная запись (Google, "
        "Microsoft, GitHub...). Затем в его меню в разделе Preferences отметьте «Run unattended», чтобы соединение "
        "сохранялось, когда никто не вошёл в Windows."),
    "Turn Funnel on for port 6006. The first time, Tailscale asks for Funnel to be allowed on your account: a page "
    "opens in your browser, agree there, and this step finishes by itself.": (
        "為 6006 連接埠開啟 Funnel。第一次使用時,Tailscale 會要你在帳號上允許 Funnel:瀏覽器會開啟一個網頁,在那裡按同意,這一步會自己完成。",
        "ポート 6006 で Funnel を有効にします。初回は、Tailscale がアカウントで Funnel を許可するよう求めます:"
        "ブラウザーでページが開くので、そこで同意すると、この手順は自動的に完了します。",
        "포트 6006에 대해 Funnel을 켭니다. 처음에는 Tailscale이 계정에서 Funnel을 허용하라고 요청합니다. "
        "브라우저에 페이지가 열리면 거기서 동의하세요. 이 단계는 자동으로 완료됩니다.",
        "Activa Funnel para el puerto 6006. La primera vez, Tailscale pide permitir Funnel en tu cuenta: se abre una "
        "página en el navegador, acepta allí y este paso termina por sí solo.",
        "Activez Funnel pour le port 6006. La première fois, Tailscale demande d'autoriser Funnel sur votre compte : "
        "une page s'ouvre dans votre navigateur, acceptez-y, et cette étape se termine d'elle-même.",
        "Schalten Sie Funnel für Port 6006 ein. Beim ersten Mal bittet Tailscale darum, Funnel für Ihr Konto zu "
        "erlauben: Im Browser öffnet sich eine Seite, stimmen Sie dort zu, und dieser Schritt schließt sich von selbst ab.",
        "Ative o Funnel para a porta 6006. Na primeira vez, o Tailscale pede que o Funnel seja permitido na sua conta: "
        "uma página abre no navegador, aceite lá, e este passo termina sozinho.",
        "Включите Funnel для порта 6006. В первый раз Tailscale попросит разрешить Funnel в вашей учётной записи: "
        "в браузере откроется страница, согласитесь там, и этот шаг завершится сам."),
    "Open the page again": ("重新開啟網頁", "ページをもう一度開く", "페이지 다시 열기", "Abrir la página de nuevo",
                            "Rouvrir la page", "Seite erneut öffnen", "Abrir a página de novo", "Открыть страницу снова"),
    "Turn Funnel on": ("開啟 Funnel", "Funnel を有効にする", "Funnel 켜기", "Activar Funnel", "Activer Funnel",
                       "Funnel einschalten", "Ativar o Funnel", "Включить Funnel"),
    "The address is reached from outside: {address}. This is checked by itself once the servers are running; a new "
    "address can take a few minutes to work the first time.": (
        "從外部能連到這個位址:{address}。伺服器啟動後會自動檢查;新位址第一次生效可能要等幾分鐘。",
        "外部からこのアドレスに到達できること:{address}。サーバーが動き始めると自動的に確認されます。"
        "新しいアドレスは、最初は使えるようになるまで数分かかることがあります。",
        "외부에서 이 주소에 연결됨: {address}. 서버가 실행되면 자동으로 확인합니다. 새 주소는 처음에 작동하기까지 몇 분 걸릴 수 있습니다.",
        "Se llega a la dirección desde fuera: {address}. Esto se comprueba solo cuando los servidores están en marcha; "
        "una dirección nueva puede tardar unos minutos en funcionar la primera vez.",
        "L'adresse est joignable de l'extérieur : {address}. C'est vérifié automatiquement une fois les serveurs en "
        "marche ; une nouvelle adresse peut mettre quelques minutes à fonctionner la première fois.",
        "Die Adresse ist von außen erreichbar: {address}. Das wird von selbst geprüft, sobald die Server laufen; eine "
        "neue Adresse kann beim ersten Mal einige Minuten brauchen.",
        "O endereço é acessível de fora: {address}. Isso é verificado sozinho quando os servidores estão em execução; "
        "um endereço novo pode levar alguns minutos para funcionar na primeira vez.",
        "Адрес доступен извне: {address}. Это проверяется автоматически, когда серверы запущены; новому адресу "
        "в первый раз может потребоваться несколько минут."),
    "The address is reached from outside. This is checked by itself once the servers are running; a new address can "
    "take a few minutes to work the first time.": (
        "從外部能連到這個位址。伺服器啟動後會自動檢查;新位址第一次生效可能要等幾分鐘。",
        "外部からこのアドレスに到達できること。サーバーが動き始めると自動的に確認されます。"
        "新しいアドレスは、最初は使えるようになるまで数分かかることがあります。",
        "외부에서 이 주소에 연결됨. 서버가 실행되면 자동으로 확인합니다. 새 주소는 처음에 작동하기까지 몇 분 걸릴 수 있습니다.",
        "Se llega a la dirección desde fuera. Esto se comprueba solo cuando los servidores están en marcha; una "
        "dirección nueva puede tardar unos minutos en funcionar la primera vez.",
        "L'adresse est joignable de l'extérieur. C'est vérifié automatiquement une fois les serveurs en marche ; une "
        "nouvelle adresse peut mettre quelques minutes à fonctionner la première fois.",
        "Die Adresse ist von außen erreichbar. Das wird von selbst geprüft, sobald die Server laufen; eine neue "
        "Adresse kann beim ersten Mal einige Minuten brauchen.",
        "O endereço é acessível de fora. Isso é verificado sozinho quando os servidores estão em execução; um endereço "
        "novo pode levar alguns minutos para funcionar na primeira vez.",
        "Адрес доступен извне. Это проверяется автоматически, когда серверы запущены; новому адресу в первый раз "
        "может потребоваться несколько минут."),
    "Tailscale is waiting for Funnel to be allowed on your account. A page has been opened in your browser: agree "
    "there, and this step finishes by itself. If no page came up, open this link:": (
        "Tailscale 正在等你在帳號上允許 Funnel。瀏覽器裡已經開啟了一個網頁:在那裡按同意,這一步會自己完成。如果網頁沒有開啟,請手動開啟這個連結:",
        "Tailscale は、アカウントで Funnel が許可されるのを待っています。ブラウザーでページを開きました:"
        "そこで同意すると、この手順は自動的に完了します。ページが開かなかった場合は、このリンクを開いてください:",
        "Tailscale이 계정에서 Funnel이 허용되기를 기다리고 있습니다. 브라우저에 페이지를 열었습니다. "
        "거기서 동의하면 이 단계는 자동으로 완료됩니다. 페이지가 열리지 않았다면 이 링크를 여세요:",
        "Tailscale está esperando a que se permita Funnel en tu cuenta. Se ha abierto una página en el navegador: "
        "acepta allí y este paso termina por sí solo. Si no se abrió ninguna página, abre este enlace:",
        "Tailscale attend que Funnel soit autorisé sur votre compte. Une page a été ouverte dans votre navigateur : "
        "acceptez-y, et cette étape se termine d'elle-même. Si aucune page ne s'est ouverte, ouvrez ce lien :",
        "Tailscale wartet darauf, dass Funnel für Ihr Konto erlaubt wird. Im Browser wurde eine Seite geöffnet: "
        "Stimmen Sie dort zu, und dieser Schritt schließt sich von selbst ab. Falls keine Seite erschienen ist, "
        "öffnen Sie diesen Link:",
        "O Tailscale está aguardando que o Funnel seja permitido na sua conta. Uma página foi aberta no navegador: "
        "aceite lá, e este passo termina sozinho. Se nenhuma página apareceu, abra este link:",
        "Tailscale ждёт, пока Funnel будет разрешён в вашей учётной записи. В браузере открыта страница: согласитесь "
        "там, и этот шаг завершится сам. Если страница не открылась, откройте эту ссылку:"),
    "Asking Tailscale…": ("正在詢問 Tailscale…", "Tailscale に問い合わせ中…", "Tailscale에 요청 중…", "Consultando a Tailscale…",
                          "Demande à Tailscale…", "Tailscale wird gefragt…", "Consultando o Tailscale…", "Запрос к Tailscale…"),
    "Funnel has not been allowed on your account yet. Open this link, agree, then press the button again:": (
        "帳號上還沒有允許 Funnel。開啟這個連結並同意,然後再按一次按鈕:",
        "アカウントで Funnel がまだ許可されていません。このリンクを開いて同意し、もう一度ボタンを押してください:",
        "계정에서 Funnel이 아직 허용되지 않았습니다. 이 링크를 열어 동의한 다음 버튼을 다시 누르세요:",
        "Funnel aún no se ha permitido en tu cuenta. Abre este enlace, acepta y vuelve a pulsar el botón:",
        "Funnel n'a pas encore été autorisé sur votre compte. Ouvrez ce lien, acceptez, puis appuyez de nouveau sur le bouton :",
        "Funnel wurde für Ihr Konto noch nicht erlaubt. Öffnen Sie diesen Link, stimmen Sie zu und drücken Sie die "
        "Schaltfläche erneut:",
        "O Funnel ainda não foi permitido na sua conta. Abra este link, aceite e pressione o botão de novo:",
        "Funnel ещё не разрешён в вашей учётной записи. Откройте эту ссылку, согласитесь и нажмите кнопку ещё раз:"),
    "Copy": ("複製", "コピー", "복사", "Copiar", "Copier", "Kopieren", "Copiar", "Копировать"),

    # ---- the log
    "Open the logs folder": ("開啟記錄資料夾", "ログフォルダーを開く", "로그 폴더 열기", "Abrir la carpeta de registros",
                             "Ouvrir le dossier des journaux", "Protokollordner öffnen", "Abrir a pasta de registros",
                             "Открыть папку журналов"),

    # ---- the first time, and the settings
    "Where should Darkroom keep its files?": (
        "Darkroom 的資料要放在哪裡?", "Darkroom のファイルをどこに置きますか?", "Darkroom의 파일을 어디에 둘까요?",
        "¿Dónde debe guardar Darkroom sus archivos?", "Où Darkroom doit-il garder ses fichiers ?",
        "Wo soll Darkroom seine Dateien ablegen?", "Onde o Darkroom deve guardar seus arquivos?",
        "Где Darkroom должен хранить свои файлы?"),
    "That drive has only {free} free, and the environment takes about 6 GB.": (
        "該磁碟只剩 {free} 可用,而環境要佔用約 6 GB。", "このドライブの空きは {free} しかなく、環境には約 6 GB 必要です。",
        "해당 드라이브의 여유 공간이 {free}뿐인데, 환경에는 약 6GB가 필요합니다.",
        "Esa unidad solo tiene {free} libres, y el entorno ocupa unos 6 GB.",
        "Ce lecteur n'a que {free} de libre, et l'environnement occupe environ 6 Go.",
        "Auf diesem Laufwerk sind nur {free} frei, und die Umgebung belegt etwa 6 GB.",
        "Essa unidade tem apenas {free} livres, e o ambiente ocupa cerca de 6 GB.",
        "На этом диске свободно только {free}, а окружение занимает около 6 ГБ."),
    "Choose a folder": ("選擇資料夾", "フォルダーを選択", "폴더 선택", "Elegir una carpeta", "Choisir un dossier", "Ordner wählen",
                        "Escolher uma pasta", "Выбрать папку"),
    "Continue": ("繼續", "続ける", "계속", "Continuar", "Continuer", "Weiter", "Continuar", "Продолжить"),
    "An environment is already there: it is used as it is, and nothing is downloaded.": (
        "這裡已經有裝好的環境:直接使用,不用下載。", "ここには既に環境があります:そのまま使用し、ダウンロードは不要です。",
        "여기에 이미 환경이 있습니다. 그대로 사용하며 다운로드하지 않습니다.",
        "Ya hay un entorno ahí: se usa tal cual y no se descarga nada.",
        "Un environnement s'y trouve déjà : il est utilisé tel quel, rien n'est téléchargé.",
        "Dort ist bereits eine Umgebung vorhanden: Sie wird unverändert verwendet, es wird nichts heruntergeladen.",
        "Já existe um ambiente ali: ele é usado como está, e nada é baixado.",
        "Там уже есть окружение: оно используется как есть, ничего не загружается."),
    "An unfinished or older environment is there: it is made again in that folder, about 3 GB to download.": (
        "這裡有一個沒裝完或舊版的環境:會在這個資料夾裡重新裝好,需下載約 3 GB。",
        "ここには未完成または古い環境があります:このフォルダーに作り直します(ダウンロード約 3 GB)。",
        "여기에 완성되지 않았거나 오래된 환경이 있습니다. 이 폴더에 다시 만들며, 약 3GB를 다운로드합니다.",
        "Hay ahí un entorno sin terminar o antiguo: se vuelve a crear en esa carpeta, unos 3 GB de descarga.",
        "Un environnement inachevé ou ancien s'y trouve : il est recréé dans ce dossier, environ 3 Go à télécharger.",
        "Dort befindet sich eine unfertige oder ältere Umgebung: Sie wird in diesem Ordner neu erstellt, etwa 3 GB Download.",
        "Há ali um ambiente inacabado ou antigo: ele é recriado nessa pasta, cerca de 3 GB para baixar.",
        "Там есть незавершённое или старое окружение: оно будет создано заново в этой папке, около 3 ГБ загрузки."),
    "Nothing is there yet: the environment is made in that folder, about 3 GB to download and 6 GB on disk.": (
        "這裡還沒有環境:會裝在這個資料夾裡,下載約 3 GB,佔用約 6 GB。",
        "ここにはまだ何もありません:このフォルダーに環境を作成します(ダウンロード約 3 GB、ディスク上で約 6 GB)。",
        "아직 아무것도 없습니다. 이 폴더에 환경을 만들며, 다운로드 약 3GB, 디스크 약 6GB입니다.",
        "Aún no hay nada ahí: el entorno se crea en esa carpeta, unos 3 GB de descarga y 6 GB en disco.",
        "Il n'y a encore rien : l'environnement est créé dans ce dossier, environ 3 Go à télécharger et 6 Go sur le disque.",
        "Dort ist noch nichts: Die Umgebung wird in diesem Ordner erstellt, etwa 3 GB Download und 6 GB auf der Festplatte.",
        "Ainda não há nada ali: o ambiente é criado nessa pasta, cerca de 3 GB para baixar e 6 GB em disco.",
        "Там пока ничего нет: окружение будет создано в этой папке, около 3 ГБ загрузки и 6 ГБ на диске."),
    "That drive has only {free} free.": (
        "該磁碟只剩 {free} 可用。", "このドライブの空きは {free} しかありません。", "해당 드라이브의 여유 공간이 {free}뿐입니다.",
        "Esa unidad solo tiene {free} libres.", "Ce lecteur n'a que {free} de libre.",
        "Auf diesem Laufwerk sind nur {free} frei.", "Essa unidade tem apenas {free} livres.",
        "На этом диске свободно только {free}."),
    "{free} free on that drive.": (
        "該磁碟可用空間 {free}。", "このドライブの空き容量は {free} です。", "해당 드라이브의 여유 공간: {free}.",
        "{free} libres en esa unidad.", "{free} de libre sur ce lecteur.", "{free} frei auf diesem Laufwerk.",
        "{free} livres nessa unidade.", "На этом диске свободно {free}."),
    "That folder cannot be written to: {error}": (
        "這個資料夾無法寫入:{error}", "このフォルダーには書き込めません:{error}", "이 폴더에 쓸 수 없습니다: {error}",
        "No se puede escribir en esa carpeta: {error}", "Impossible d'écrire dans ce dossier : {error}",
        "In diesen Ordner kann nicht geschrieben werden: {error}", "Não é possível gravar nessa pasta: {error}",
        "В эту папку нельзя записать: {error}"),
    "Start with Windows": ("開機自動啟動", "Windows と同時に起動", "Windows 시작 시 실행", "Iniciar con Windows",
                           "Démarrer avec Windows", "Mit Windows starten", "Iniciar com o Windows", "Запускать вместе с Windows"),
    "Language": ("語言", "言語", "언어", "Idioma", "Langue", "Sprache", "Idioma", "Язык"),
    "Where Darkroom keeps its files": (
        "資料存放位置", "Darkroom のファイルの場所", "Darkroom 파일 위치", "Dónde guarda Darkroom sus archivos",
        "Emplacement des fichiers de Darkroom", "Speicherort der Darkroom-Dateien", "Onde o Darkroom guarda seus arquivos",
        "Где Darkroom хранит файлы"),
    "Environment: {state}": ("執行環境:{state}", "環境:{state}", "환경: {state}", "Entorno: {state}", "Environnement : {state}",
                             "Umgebung: {state}", "Ambiente: {state}", "Окружение: {state}"),
    "Change the folder": ("變更位置", "フォルダーを変更", "폴더 변경", "Cambiar la carpeta", "Changer de dossier", "Ordner ändern",
                          "Alterar a pasta", "Изменить папку"),
    "Keep Darkroom's files in this folder?": (
        "要把 Darkroom 的資料放到這個資料夾嗎?", "Darkroom のファイルをこのフォルダーに置きますか?", "Darkroom의 파일을 이 폴더에 둘까요?",
        "¿Guardar los archivos de Darkroom en esta carpeta?", "Garder les fichiers de Darkroom dans ce dossier ?",
        "Die Dateien von Darkroom in diesem Ordner ablegen?", "Guardar os arquivos do Darkroom nesta pasta?",
        "Хранить файлы Darkroom в этой папке?"),
    "The servers are stopped and started again from there. What is in the folder used now stays in it, the scans and "
    "scenes too: {old}. The access token goes along, so headsets stay paired.": (
        "伺服器會停止,並從新位置重新啟動。現在這個資料夾裡的東西(包括掃描和場景)留在原處:{old}。存取權杖會帶過去,頭戴裝置不用重新配對。",
        "サーバーを停止し、そこから再起動します。現在のフォルダーにあるものは、スキャンやシーンも含めてそのまま残ります:{old}。"
        "アクセストークンは引き継がれるので、ヘッドセットはペアリングされたままです。",
        "서버를 중지하고 그 위치에서 다시 시작합니다. 지금 사용 중인 폴더의 내용은 스캔과 장면을 포함해 그대로 남습니다: {old}. "
        "액세스 토큰은 함께 옮겨지므로 헤드셋은 페어링된 상태로 유지됩니다.",
        "Los servidores se detienen y se vuelven a iniciar desde allí. Lo que hay en la carpeta que se usa ahora se queda "
        "en ella, también los escaneos y las escenas: {old}. El token de acceso se lleva consigo, así que los visores "
        "siguen vinculados.",
        "Les serveurs sont arrêtés puis relancés depuis cet emplacement. Ce que contient le dossier utilisé actuellement "
        "y reste, scans et scènes compris : {old}. Le jeton d'accès suit, les casques restent donc associés.",
        "Die Server werden gestoppt und von dort neu gestartet. Was im jetzt verwendeten Ordner liegt, bleibt dort, auch "
        "die Scans und Szenen: {old}. Das Zugriffstoken wird mitgenommen, sodass Headsets gekoppelt bleiben.",
        "Os servidores são interrompidos e iniciados de novo a partir dali. O que está na pasta usada agora fica nela, "
        "inclusive os escaneamentos e as cenas: {old}. O token de acesso vai junto, então os headsets continuam pareados.",
        "Серверы будут остановлены и запущены заново оттуда. Содержимое используемой сейчас папки, включая сканы и "
        "сцены, останется в ней: {old}. Токен доступа переносится, поэтому гарнитуры останутся привязанными."),
    "Use this folder": ("使用這個資料夾", "このフォルダーを使用", "이 폴더 사용", "Usar esta carpeta", "Utiliser ce dossier",
                        "Diesen Ordner verwenden", "Usar esta pasta", "Использовать эту папку"),
    "Darkroom's folder is now {folder}": (
        "資料存放位置已改為 {folder}", "Darkroom のフォルダーを {folder} に変更しました", "Darkroom 폴더가 {folder}(으)로 변경되었습니다",
        "La carpeta de Darkroom es ahora {folder}", "Le dossier de Darkroom est désormais {folder}",
        "Der Ordner von Darkroom ist jetzt {folder}", "A pasta do Darkroom agora é {folder}", "Папка Darkroom теперь {folder}"),
    "Scans and scenes": ("掃描與場景", "スキャンとシーン", "스캔과 장면", "Escaneos y escenas", "Scans et scènes",
                         "Scans und Szenen", "Escaneamentos e cenas", "Сканы и сцены"),
    "The scans received, the scenes built from them and the recorded runs: {size}": (
        "收到的掃描、由它們建成的場景和錄下的訓練過程:{size}", "受信したスキャン、そこから構築したシーン、記録した学習:{size}",
        "받은 스캔, 그로부터 만든 장면, 기록된 학습: {size}",
        "Los escaneos recibidos, las escenas creadas a partir de ellos y los entrenamientos grabados: {size}",
        "Les scans reçus, les scènes construites à partir d'eux et les entraînements enregistrés : {size}",
        "Die empfangenen Scans, die daraus erstellten Szenen und die aufgezeichneten Trainingsläufe: {size}",
        "Os escaneamentos recebidos, as cenas criadas a partir deles e os treinos gravados: {size}",
        "Полученные сканы, построенные по ним сцены и записанные обучения: {size}"),
    "Cache and logs": ("快取與記錄", "キャッシュとログ", "캐시와 로그", "Caché y registros", "Cache et journaux",
                       "Cache und Protokolle", "Cache e registros", "Кэш и журналы"),
    "What was left over from making the environment, and the logs: {size}": (
        "安裝環境時留下的暫存檔和記錄:{size}", "環境の作成で残ったファイルとログ:{size}", "환경을 만들고 남은 파일과 로그: {size}",
        "Lo que quedó de crear el entorno, y los registros: {size}",
        "Ce qui reste de la création de l'environnement, et les journaux : {size}",
        "Reste vom Erstellen der Umgebung und die Protokolle: {size}",
        "O que sobrou da criação do ambiente, e os registros: {size}", "Остатки от создания окружения и журналы: {size}"),
    "measuring…": ("正在統計…", "計測中…", "측정 중…", "midiendo…", "mesure…", "wird gemessen…", "medindo…", "подсчёт…"),
    "Delete": ("刪除", "削除", "삭제", "Eliminar", "Supprimer", "Löschen", "Excluir", "Удалить"),
    "Delete every scan and scene?": (
        "要刪除所有掃描和場景嗎?", "すべてのスキャンとシーンを削除しますか?", "모든 스캔과 장면을 삭제할까요?",
        "¿Eliminar todos los escaneos y escenas?", "Supprimer tous les scans et toutes les scènes ?",
        "Alle Scans und Szenen löschen?", "Excluir todos os escaneamentos e cenas?", "Удалить все сканы и сцены?"),
    "{size} in all: the scans received, the scenes built from them and the recorded runs. This cannot be undone.": (
        "共 {size}:收到的掃描、由它們建成的場景和錄下的訓練過程。刪除後無法復原。",
        "合計 {size}:受信したスキャン、そこから構築したシーン、記録した学習。この操作は元に戻せません。",
        "모두 {size}: 받은 스캔, 그로부터 만든 장면, 기록된 학습. 되돌릴 수 없습니다.",
        "{size} en total: los escaneos recibidos, las escenas creadas a partir de ellos y los entrenamientos grabados. "
        "No se puede deshacer.",
        "{size} en tout : les scans reçus, les scènes construites à partir d'eux et les entraînements enregistrés. "
        "Cette action est irréversible.",
        "Insgesamt {size}: die empfangenen Scans, die daraus erstellten Szenen und die aufgezeichneten Trainingsläufe. "
        "Das lässt sich nicht rückgängig machen.",
        "{size} ao todo: os escaneamentos recebidos, as cenas criadas a partir deles e os treinos gravados. "
        "Isso não pode ser desfeito.",
        "Всего {size}: полученные сканы, построенные по ним сцены и записанные обучения. Это нельзя отменить."),
    "Delete the cache and the logs?": (
        "要刪除快取和記錄嗎?", "キャッシュとログを削除しますか?", "캐시와 로그를 삭제할까요?", "¿Eliminar la caché y los registros?",
        "Supprimer le cache et les journaux ?", "Cache und Protokolle löschen?", "Excluir o cache e os registros?",
        "Удалить кэш и журналы?"),
    "{size} in all. A log that a running server is writing stays.": (
        "共 {size}。執行中的伺服器還在寫入的記錄會保留。", "合計 {size}。実行中のサーバーが書き込んでいるログは残ります。",
        "모두 {size}. 실행 중인 서버가 기록 중인 로그는 남습니다.",
        "{size} en total. Se conserva el registro en el que esté escribiendo un servidor en marcha.",
        "{size} en tout. Un journal qu'un serveur en marche est en train d'écrire est conservé.",
        "Insgesamt {size}. Ein Protokoll, in das ein laufender Server schreibt, bleibt erhalten.",
        "{size} ao todo. Um registro que um servidor em execução esteja gravando permanece.",
        "Всего {size}. Журнал, в который пишет работающий сервер, останется."),
    "Cancel": ("取消", "キャンセル", "취소", "Cancelar", "Annuler", "Abbrechen", "Cancelar", "Отмена"),
    "OK": ("好", "OK", "확인", "Aceptar", "OK", "OK", "OK", "ОК"),

    # ---- closing, and a port that is taken
    "Close Darkroom Backend?": ("要關閉 Darkroom Backend 嗎?", "Darkroom Backend を閉じますか?", "Darkroom Backend를 닫을까요?",
                                "¿Cerrar Darkroom Backend?", "Fermer Darkroom Backend ?", "Darkroom Backend schließen?",
                                "Fechar o Darkroom Backend?", "Закрыть Darkroom Backend?"),
    "A scene is being trained, and closing stops the servers. Minimized, the program keeps running, with its icon in "
    "the tray by the clock.": (
        "正在訓練場景,關閉會停止伺服器。最小化後程式繼續執行,圖示在時鐘旁的系統匣裡。",
        "シーンを学習中です。閉じるとサーバーが停止します。最小化するとプログラムは動き続け、時計のそばの通知領域にアイコンが残ります。",
        "장면을 학습 중이며, 닫으면 서버가 중지됩니다. 최소화하면 프로그램은 계속 실행되고 시계 옆 시스템 트레이에 아이콘이 남습니다.",
        "Se está entrenando una escena, y cerrar detiene los servidores. Minimizado, el programa sigue en marcha, con "
        "su icono en la bandeja del sistema, junto al reloj.",
        "Une scène est en cours d'entraînement, et fermer arrête les serveurs. Réduit, le programme continue de tourner, "
        "son icône dans la zone de notification, près de l'horloge.",
        "Eine Szene wird gerade trainiert, und Schließen stoppt die Server. Minimiert läuft das Programm weiter, mit "
        "seinem Symbol im Infobereich neben der Uhr.",
        "Uma cena está sendo treinada, e fechar interrompe os servidores. Minimizado, o programa continua em execução, "
        "com seu ícone na bandeja do sistema, perto do relógio.",
        "Идёт обучение сцены, а закрытие остановит серверы. В свёрнутом виде программа продолжает работать, её значок "
        "остаётся в области уведомлений рядом с часами."),
    "Closing stops the servers. Minimized, the program keeps running, with its icon in the tray by the clock.": (
        "關閉會停止伺服器。最小化後程式繼續執行,圖示在時鐘旁的系統匣裡。",
        "閉じるとサーバーが停止します。最小化するとプログラムは動き続け、時計のそばの通知領域にアイコンが残ります。",
        "닫으면 서버가 중지됩니다. 최소화하면 프로그램은 계속 실행되고 시계 옆 시스템 트레이에 아이콘이 남습니다.",
        "Cerrar detiene los servidores. Minimizado, el programa sigue en marcha, con su icono en la bandeja del sistema, "
        "junto al reloj.",
        "Fermer arrête les serveurs. Réduit, le programme continue de tourner, son icône dans la zone de notification, "
        "près de l'horloge.",
        "Schließen stoppt die Server. Minimiert läuft das Programm weiter, mit seinem Symbol im Infobereich neben der Uhr.",
        "Fechar interrompe os servidores. Minimizado, o programa continua em execução, com seu ícone na bandeja do "
        "sistema, perto do relógio.",
        "Закрытие остановит серверы. В свёрнутом виде программа продолжает работать, её значок остаётся в области "
        "уведомлений рядом с часами."),
    "Minimize to the tray": ("最小化到系統匣", "通知領域に最小化", "트레이로 최소화", "Minimizar a la bandeja",
                             "Réduire dans la zone de notification", "In den Infobereich minimieren",
                             "Minimizar para a bandeja", "Свернуть в область уведомлений"),
    "Open Darkroom Backend": ("開啟 Darkroom Backend", "Darkroom Backend を開く", "Darkroom Backend 열기",
                              "Abrir Darkroom Backend", "Ouvrir Darkroom Backend", "Darkroom Backend öffnen",
                              "Abrir o Darkroom Backend", "Открыть Darkroom Backend"),
    "Quit": ("結束", "終了", "종료", "Salir", "Quitter", "Beenden", "Sair", "Выйти"),
    "Quit Darkroom Backend?": ("要結束 Darkroom Backend 嗎?", "Darkroom Backend を終了しますか?", "Darkroom Backend를 종료할까요?",
                               "¿Salir de Darkroom Backend?", "Quitter Darkroom Backend ?", "Darkroom Backend beenden?",
                               "Sair do Darkroom Backend?", "Выйти из Darkroom Backend?"),
    "A scene is being trained, and quitting stops the servers.": (
        "正在訓練場景,結束會停止伺服器。", "シーンを学習中です。終了するとサーバーが停止します。", "장면을 학습 중이며, 종료하면 서버가 중지됩니다.",
        "Se está entrenando una escena, y salir detiene los servidores.",
        "Une scène est en cours d'entraînement, et quitter arrête les serveurs.",
        "Eine Szene wird gerade trainiert, und Beenden stoppt die Server.",
        "Uma cena está sendo treinada, e sair interrompe os servidores.",
        "Идёт обучение сцены, а выход остановит серверы."),
    "Close": ("關閉", "閉じる", "닫기", "Cerrar", "Fermer", "Schließen", "Fechar", "Закрыть"),
    "ports in use by another program": (
        "連接埠被其他程式佔用", "ポートは別のプログラムが使用中です", "다른 프로그램이 포트를 사용 중", "puertos en uso por otro programa",
        "ports utilisés par un autre programme", "Ports werden von einem anderen Programm verwendet",
        "portas em uso por outro programa", "порты заняты другой программой"),
    "Port {port} is in use": ("{port} 連接埠被佔用", "ポート {port} は使用中です", "포트 {port}이(가) 사용 중입니다",
                              "El puerto {port} está en uso", "Le port {port} est utilisé", "Port {port} wird verwendet",
                              "A porta {port} está em uso", "Порт {port} занят"),
    "Another program is listening on it:\n{holder}\n\nIf it is a Darkroom server you started by hand, stop it (and "
    "python scripts/always_on.py uninstall), then open this program again.": (
        "另一個程式正在佔用它:\n{holder}\n\n如果那是你手動啟動的 Darkroom 伺服器,請先停掉它"
        "(並執行 python scripts/always_on.py uninstall),然後重新開啟本程式。",
        "別のプログラムが待ち受けています:\n{holder}\n\n手動で起動した Darkroom サーバーであれば、それを停止し"
        "(python scripts/always_on.py uninstall も実行)、このプログラムを開き直してください。",
        "다른 프로그램이 이 포트를 사용하고 있습니다:\n{holder}\n\n직접 시작한 Darkroom 서버라면 그것을 중지하고"
        "(python scripts/always_on.py uninstall 실행) 이 프로그램을 다시 여세요.",
        "Otro programa está escuchando en él:\n{holder}\n\nSi es un servidor de Darkroom que iniciaste a mano, detenlo "
        "(y ejecuta python scripts/always_on.py uninstall) y vuelve a abrir este programa.",
        "Un autre programme l'écoute :\n{holder}\n\nS'il s'agit d'un serveur Darkroom lancé à la main, arrêtez-le "
        "(et lancez python scripts/always_on.py uninstall), puis rouvrez ce programme.",
        "Ein anderes Programm lauscht darauf:\n{holder}\n\nWenn es ein von Hand gestarteter Darkroom-Server ist, "
        "stoppen Sie ihn (und führen Sie python scripts/always_on.py uninstall aus) und öffnen Sie dieses Programm erneut.",
        "Outro programa está escutando nela:\n{holder}\n\nSe for um servidor do Darkroom iniciado manualmente, "
        "interrompa-o (e execute python scripts/always_on.py uninstall) e abra este programa de novo.",
        "Его слушает другая программа:\n{holder}\n\nЕсли это сервер Darkroom, запущенный вручную, остановите его "
        "(и выполните python scripts/always_on.py uninstall), затем откройте эту программу снова."),

    # ---- making the environment, as said in the log
    "Putting the server's code in place": (
        "正在放置伺服器程式碼", "サーバーのコードを配置しています", "서버 코드를 배치하는 중", "Colocando el código del servidor",
        "Mise en place du code du serveur", "Der Code des Servers wird eingerichtet",
        "Colocando o código do servidor no lugar", "Размещение кода сервера"),
    "Making the Python environment: about 3 GB to download, 6 GB on disk, once": (
        "正在準備 Python 環境:下載約 3 GB,佔用約 6 GB,只需一次",
        "Python 環境を作成しています:ダウンロード約 3 GB、ディスク上で約 6 GB(初回のみ)",
        "Python 환경을 만드는 중: 다운로드 약 3GB, 디스크 약 6GB, 한 번만",
        "Creando el entorno de Python: unos 3 GB de descarga y 6 GB en disco, una sola vez",
        "Création de l'environnement Python : environ 3 Go à télécharger, 6 Go sur le disque, une seule fois",
        "Die Python-Umgebung wird erstellt: etwa 3 GB Download, 6 GB auf der Festplatte, einmalig",
        "Criando o ambiente Python: cerca de 3 GB para baixar e 6 GB em disco, uma única vez",
        "Создание окружения Python: около 3 ГБ загрузки, 6 ГБ на диске, один раз"),
    "Fetching uv, which installs Python and its packages": (
        "正在下載 uv(用來安裝 Python 和套件)", "uv(Python とパッケージのインストーラー)を取得しています",
        "Python과 패키지를 설치하는 uv를 가져오는 중", "Descargando uv, que instala Python y sus paquetes",
        "Récupération de uv, qui installe Python et ses paquets", "uv wird geladen, das Python und seine Pakete installiert",
        "Baixando o uv, que instala o Python e seus pacotes", "Загрузка uv, который устанавливает Python и пакеты"),
    "PyTorch with CUDA (the large one: 2.5 GB)": (
        "含 CUDA 的 PyTorch(最大的一項:2.5 GB)", "CUDA 対応 PyTorch(最大のもの:2.5 GB)", "CUDA 지원 PyTorch(가장 큰 항목: 2.5GB)",
        "PyTorch con CUDA (el grande: 2,5 GB)", "PyTorch avec CUDA (le plus gros : 2,5 Go)",
        "PyTorch mit CUDA (das große Paket: 2,5 GB)", "PyTorch com CUDA (o maior: 2,5 GB)",
        "PyTorch с CUDA (самый большой: 2,5 ГБ)"),
    "The other packages": ("其餘套件", "その他のパッケージ", "나머지 패키지", "Los demás paquetes", "Les autres paquets",
                           "Die übrigen Pakete", "Os outros pacotes", "Остальные пакеты"),
    "Installing: {name}": ("正在安裝:{name}", "インストール中:{name}", "설치 중: {name}", "Instalando: {name}",
                           "Installation : {name}", "Installation: {name}", "Instalando: {name}", "Установка: {name}"),
    "Installing {name} failed. The lines above say why; starting the program again tries again.": (
        "安裝 {name} 失敗,原因見上面幾行;重新開啟程式會再試一次。",
        "{name} のインストールに失敗しました。理由は上の行にあります。プログラムを再起動すると再試行します。",
        "{name} 설치에 실패했습니다. 이유는 위 줄에 있습니다. 프로그램을 다시 시작하면 다시 시도합니다.",
        "No se pudo instalar {name}. Las líneas anteriores explican por qué; al volver a abrir el programa se intenta de nuevo.",
        "L'installation de {name} a échoué. Les lignes ci-dessus disent pourquoi ; relancer le programme réessaie.",
        "Die Installation von {name} ist fehlgeschlagen. Die Zeilen darüber nennen den Grund; ein Neustart des "
        "Programms versucht es erneut.",
        "A instalação de {name} falhou. As linhas acima dizem o motivo; abrir o programa de novo tenta outra vez.",
        "Не удалось установить {name}. Причина — в строках выше; при повторном запуске программа попробует снова."),
    "Fetching gsplat's examples (its COLMAP reader)": (
        "正在下載 gsplat 的 examples(讀取 COLMAP 用)", "gsplat の examples(COLMAP リーダー)を取得しています",
        "gsplat의 examples(COLMAP 리더)를 가져오는 중", "Descargando los ejemplos de gsplat (su lector de COLMAP)",
        "Récupération des exemples de gsplat (son lecteur COLMAP)", "Die Beispiele von gsplat werden geladen (sein COLMAP-Leser)",
        "Baixando os exemplos do gsplat (seu leitor de COLMAP)", "Загрузка примеров gsplat (его читатель COLMAP)"),
    "Could not download {url}: {error}": (
        "下載失敗 {url}:{error}", "{url} をダウンロードできませんでした:{error}", "{url}을(를) 다운로드하지 못했습니다: {error}",
        "No se pudo descargar {url}: {error}", "Impossible de télécharger {url} : {error}",
        "{url} konnte nicht heruntergeladen werden: {error}", "Não foi possível baixar {url}: {error}",
        "Не удалось загрузить {url}: {error}"),
    "The environment is ready; starting the servers": (
        "環境已就緒,正在啟動伺服器", "環境の準備ができました。サーバーを起動しています", "환경이 준비되었습니다. 서버를 시작하는 중",
        "El entorno está listo; iniciando los servidores", "L'environnement est prêt ; démarrage des serveurs",
        "Die Umgebung ist bereit; die Server werden gestartet", "O ambiente está pronto; iniciando os servidores",
        "Окружение готово; запуск серверов"),
    "No NVIDIA graphics card was found (nvidia-smi gave no answer). Darkroom trains on one: install NVIDIA's current "
    "driver, or use a computer that has such a card.": (
        "找不到 NVIDIA 顯示卡(nvidia-smi 沒有回應)。Darkroom 的訓練需要它:請安裝 NVIDIA 最新驅動程式,或改用有 NVIDIA 顯示卡的電腦。",
        "NVIDIA グラフィックカードが見つかりません(nvidia-smi が応答しません)。Darkroom の学習にはこれが必要です:"
        "NVIDIA の最新ドライバーをインストールするか、NVIDIA カードを搭載したコンピューターを使用してください。",
        "NVIDIA 그래픽 카드를 찾지 못했습니다(nvidia-smi가 응답하지 않음). Darkroom은 이 카드로 학습합니다. "
        "NVIDIA 최신 드라이버를 설치하거나 NVIDIA 카드가 있는 컴퓨터를 사용하세요.",
        "No se encontró ninguna tarjeta gráfica NVIDIA (nvidia-smi no respondió). Darkroom entrena con una: instala el "
        "controlador actual de NVIDIA o usa un equipo que tenga una.",
        "Aucune carte graphique NVIDIA n'a été trouvée (nvidia-smi n'a pas répondu). Darkroom en a besoin pour "
        "l'entraînement : installez le pilote NVIDIA actuel ou utilisez un ordinateur équipé d'une telle carte.",
        "Es wurde keine NVIDIA-Grafikkarte gefunden (nvidia-smi hat nicht geantwortet). Darkroom trainiert auf einer "
        "solchen Karte: Installieren Sie den aktuellen NVIDIA-Treiber oder verwenden Sie einen Computer mit einer "
        "solchen Karte.",
        "Nenhuma placa de vídeo NVIDIA foi encontrada (o nvidia-smi não respondeu). O Darkroom treina com uma: instale "
        "o driver atual da NVIDIA ou use um computador que tenha essa placa.",
        "Видеокарта NVIDIA не найдена (nvidia-smi не ответил). Darkroom обучает на такой карте: установите актуальный "
        "драйвер NVIDIA или используйте компьютер с такой картой."),
}

OTHER = {english: dict(zip(ORDER, said)) for english, said in _SAID.items()}


def check() -> int:
    """How many things are wrong between what darkroom_backend.py says and what is here; each is printed."""
    tree = ast.parse(Path(__file__).with_name("darkroom_backend.py").read_text(encoding="utf-8"))
    said, wrong = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "say":
            first = node.args[0] if node.args else None
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                said.append(first.value)
            else:
                wrong.append(f"line {node.lineno}: say() is given something other than plain words, which cannot be looked up")

    def names(text: str) -> set:
        return set(re.findall(r"\{(\w+)\}", text))

    for english in dict.fromkeys(said):
        if english not in _SAID:
            wrong.append(f"not here at all: {english!r}")
    for english, row in _SAID.items():
        if english not in said:
            wrong.append(f"no longer said: {english!r}")
        if len(row) != len(ORDER):
            wrong.append(f"{len(row)} languages where {len(ORDER)} are wanted: {english!r}")
        for language, text in zip(ORDER, row):
            if names(text) != names(english):
                wrong.append(f"{language} has other {{names}} than the English: {english!r}")
            if not text.strip():
                wrong.append(f"{language} is empty: {english!r}")
    for line in wrong:
        print(line)
    print(f"{len(dict.fromkeys(said))} things said, {len(ORDER)} languages besides English and Chinese: "
          + ("all there" if not wrong else f"{len(wrong)} to put right"))
    return len(wrong)


if __name__ == "__main__":
    sys.exit(1 if check() else 0)
