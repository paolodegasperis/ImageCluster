# ImageCluster Compare

**Compare** mette a confronto le graduatorie di più modelli sulla stessa collezione. Ogni prova conserva query, modelli, immagini candidate, punteggi e valutazioni, così puoi riaprire i risultati o esportarli. Questa guida usa i nomi dei comandi dell'interfaccia inglese.

## 1. Configura la sessione

1. Avvia ImageCluster e apri **Compare** dalla [dashboard locale](http://127.0.0.1:8765/).
2. Seleziona **New session** e assegna un nome riconoscibile.
3. Scegli una cartella sotto `img` oppure inserisci il percorso assoluto di una cartella locale. Usa **Scan folder** per controllare quante immagini sono state individuate. È il conteggio iniziale, prima delle verifiche di leggibilità e degli eventuali scarti in fase di elaborazione.
4. Seleziona almeno due modelli. **Model card** apre la scheda del modello. **Requirements** mostra dipendenze e indicazioni hardware. Un modello con ricerca I2I può convivere nella stessa sessione con uno che supporta anche T2I.
5. Premi **Create session and prepare**. Il pannello di avanzamento indica quale modello è in lavorazione. La preparazione procede in sequenza e riutilizza un indice compatibile quando disponibile. **Corpus manifest and preparations** mostra il manifest e i dati tecnici della preparazione, incluse le esclusioni.

L'indice associa ogni immagine a un *embedding*, un vettore numerico che rappresenta l'immagine per quel modello. Ogni modello usa il proprio spazio di rappresentazione. Compare ordina i candidati con la **cosine similarity**, calcolata sui vettori normalizzati.

## 2. Esegui una prova

| Campo | Come usarlo |
|---|---|
| **Retrieval task** | **Text-to-Image (T2I)** cerca immagini con una descrizione scritta. **Image-to-Image (I2I)** parte da un'immagine del corpus o da un file esterno. |
| **Original query** | In T2I inserisci il testo che vuoi confrontare, nella lingua scelta per la prova. Registra eventuali varianti come prove distinte. |
| **Corpus image / External image** | In I2I seleziona una sola sorgente. Se l'immagine della query è nel corpus, viene esclusa dalla graduatoria insieme alle copie con lo stesso hash. |
| **Relevance criterion** | Annota cosa consideri pertinente prima di osservare le graduatorie. Per esempio, «devono essere riconoscibili una figura femminile, un cane e un ambiente boschivo». Il campo serve alla valutazione umana e viene conservato nel report. |
| **Top-K** | Numero massimo di immagini da restituire per modello. Se il corpus candidato è più piccolo, il K effettivo si riduce per tutti. |
| **Models to query** | Seleziona i modelli da interrogare. Controlla le capacità e gli eventuali prefissi dichiarati accanto al nome. |

Premi **Run new trial**. Compare prepara la query, trova i candidati comuni, calcola le graduatorie e salva la prova. Puoi scegliere una prova precedente con **Recorded trial** e ripartire dai suoi parametri con **Use this trial’s configuration**. Ogni nuova esecuzione crea una prova distinta.

## 3. Leggi il riepilogo

Considera una prova con la query «Un sentiero nel bosco», 165 candidati e Top-K 10.

- **Search task · Text to image (T2I)** indica che la graduatoria parte da quella descrizione.
- **Candidate images (N) · 165** indica che i modelli che hanno potuto eseguire la ricerca hanno classificato lo stesso insieme di 165 immagini. Il conteggio iniziale della cartella può essere più alto.
- **Results per model (K) · 10** indica che ogni graduatoria completata contiene fino a dieci immagini. Qui il numero richiesto e quello effettivo coincidono.
- **Candidate corpus** mostra quante immagini sono state incluse o escluse. Apri **Included image filenames** o **Excluded images and reasons** per consultare i file. Il corpus effettivo è l'intersezione delle immagini valide dei modelli che hanno potuto elaborare la query, dopo le esclusioni. Un file può rimanere fuori per un problema di lettura, un embedding mancante o invalido, oppure perché riproduce il file usato come query.
- **Help with trial results** raccoglie le spiegazioni essenziali nella pagina.

## 4. Esplora la graduatoria di un modello

- Apri la tab del modello. **Search completed** indica che ha prodotto la graduatoria. **Query not supported** indica una capacità assente. **Processing error** indica che il modello o la ricerca hanno incontrato un errore. **Not selected** indica che il modello era in sessione ma non è stato scelto per quella prova.
- **Supported searches** riepiloga i task dichiarati. **Model card** apre le informazioni sul modello, sul checkpoint e sui requisiti.
- **Text input** spiega come il modello ha ricevuto il testo. Per esempio, EmbeddingGemma 2 può ricevere `task: search result | query: Un sentiero nel bosco`, mentre Qwen3-VL può ricevere il testo originale. Il prefisso è registrato nel protocollo del modello. Il tokenizer prepara l'input per l'encoder, e **Truncated** indica se si è potuto accertare che il limite di contesto ha tagliato parte del testo.
- La griglia mostra nome del file, posizione e punteggio. Il filtro agisce sui risultati già salvati e conserva le posizioni originali. Seleziona una miniatura per l'anteprima e usa le frecce o i pulsanti per passare alla precedente o alla successiva.
- **How to read similarity scores** spiega come leggere la cosine similarity. Usa i punteggi per capire l'ordine **all'interno della graduatoria del modello**. Per confrontare modelli, osserva quali immagini emergono e quanto rispondono al criterio.
- **Timing and technical record** mostra i dati di preparazione, cache e query. I tempi possono comprendere lavoro diverso, come caricare il checkpoint o leggere un vettore già calcolato.
- Assegna, se utile, un **Utility rating** da 1 a 5 e scrivi un'osservazione. **Unrated** lascia aperta la valutazione. Premi **Save evaluation** per salvarla.

## 5. Confronta due graduatorie

Usa **Compare rankings** oppure apri **Compare Side by Side**. Scegli due modelli con una ricerca completata nella stessa prova. Le miniature riportano anche la posizione nella lista dell'altro modello, quando presente. **Shared images only** filtra le liste senza ricalcolare le metriche.

| Indicatore | Significato |
|---|---|
| **Shared images** | Conteggio delle immagini presenti in entrambe le graduatorie. |
| **Top-K overlap** | Immagini comuni divise per K effettivo. Con 4 immagini comuni su 10, è il 40%. |
| **Jaccard index** | Immagini comuni divise per il numero di immagini distinte nelle due liste. Con 4 comuni su due liste da 10, è 4/16 = 0,25. |
| **Minimum overlap** | Quota minima inevitabile quando ciascuna lista seleziona più della metà dei candidati. Quando K = N, entrambe selezionano tutte le immagini e le metriche di sovrapposizione perdono potere informativo. |

Queste metriche descrivono la convergenza della selezione. L'ordine delle immagini si legge nelle posizioni incrociate. La pertinenza si valuta guardando le opere alla luce del criterio di ricerca. Puoi salvare un'osservazione relativa alla coppia sotto le due graduatorie.

## 6. Riapri, estendi ed esporta

- Usa **Saved session → Open** per consultare una sessione e le prove già registrate.
- **Prepare or add models** costruisce gli indici mancanti. Le prove precedenti mantengono le proprie graduatorie e condizioni. I dati della sessione e le immagini query esterne sono conservati localmente nella cartella `.compare/`.
- **Document the session** raccoglie le conclusioni. Premi **Save conclusions** dopo averle scritte.
- **Download HTML** crea un report consultabile offline e stampabile dal browser. Scegli miniature ridotte o standard solo se puoi condividere le immagini. L'opzione **Without thumbnails** conserva identificativi e riferimenti.
- **Download JSON** esporta la struttura della sessione, incluse query, graduatorie, impostazioni, esclusioni e annotazioni, senza incorporare i file immagine. Per ripetere una prova su un'altra macchina servono anche il corpus originale e i checkpoint documentati.
