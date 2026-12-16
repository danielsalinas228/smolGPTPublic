# smolGPT

### Un GPT pequeño, escrito desde cero, para cuentos latinoamericanos en español

Daniel Salinas · Proyecto integrador · Opción A

Notebook completo, con el código y todos los resultados: [smolGPT_es.ipynb](../smolGPT_es.ipynb)

---

## 1. La pregunta

**¿Qué hace que un GPT pequeño escriba mejor en español: la arquitectura, el muestreo o los datos?**

- Construir un GPT completo **desde cero** en PyTorch: tokenizador, atención, entrenamiento y muestreo.
- Medir **un cambio a la vez**, contra una línea base fija y conociendo el ruido entre semillas.
- Escalar después los datos y el tamaño del modelo según las **leyes de escalamiento** (Chinchilla).

---

## 2. Los datos

| etapa | corpus | tokens únicos |
|---|---|---|
| Experimentos 1–3 | 718 cuentos (Borges, Cortázar, Monterroso, Arreola, Rulfo, Benedetti, …) | ~1.3M |
| Sección 11 | + ~200 libros en PDF | 12.9M |
| Sección 13 | + 718 libros de Project Gutenberg y EPUB de archive.org | 87M |
| Sección 14 | + 67 mil artículos de Wikipedia en español, filtrados por tema | 212M |

- Limpieza: pies de página, codificación, normalización Unicode NFC y deduplicación por huellas.
- Validación separada **por cuento**, no por fragmento.

---

## 3. El modelo

- **Tokenizador BPE a nivel de byte**, escrito desde cero, con pre-tokenización pensada para el español.
  4096 tokens: 3.5 caracteres por token, 1.64 tokens por palabra.
- **Transformer decoder:**
  - embeddings de token y de posición;
  - atención causal multi-cabeza;
  - MLP;
  - bloques pre-norm con conexiones residuales;
  - cabeza LM atada a los embeddings.
- **Entrenamiento:**
  - AdamW, con warmup y decaimiento coseno;
  - bf16 y recorte de gradiente;
  - dropout y parada temprana.

---

## 4. La línea base

El modelo de referencia de los experimentos: cada uno cambia **una sola cosa** y se compara contra él.

| | línea base |
|---|---|
| arquitectura | estilo GPT-2: 6 capas, 8 cabezas, ancho 256, contexto 256 |
| detalles | embeddings de posición aprendidos, LayerNorm, MLP estándar |
| vocabulario | 4096 tokens |
| parámetros | **5.84M** |
| datos | solo los 718 cuentos (~1.3M tokens) |
| entrenamiento | 5000 pasos de 8192 tokens (32 ventanas de 256) |
| resultado | perplejidad de validación **62.3**, es decir 1.703 BPC |

- Al entrenarla con 3 semillas distintas da 62.56 ± 0.23, es decir **~0.4% de ruido**.
  Las diferencias menores a ~1% no significan nada.
- El Experimento 1 cambia capas, cabezas o contexto; el 3, el vocabulario; el 4, RoPE, RMSNorm o SwiGLU.
- Desde la sección 11 cambian los datos y el tamaño del modelo, así que la referencia pasa a ser `stories_only`:
  8.4M de parámetros, solo cuentos, 1.690 BPC.

---

## 5. Experimento 1: capas, cabezas y contexto

| barrido | valores | perplejidad de validación |
|---|---|---|
| capas | 2 / 4 / **6** / 8 | 77.7 / 67.1 / **62.3** / 60.4 |
| cabezas | 1 / 2 / 4 / **8** / 16 | 65.6 / 63.8 / 63.0 / **62.3** / 62.7 |
| contexto | 64 / 128 / **256** / 512 | 59.8 / 60.9 / **62.3** / 67.0 |

![Experimento 1](../results/exp1_perplexity.png)

- La **profundidad** es lo que más ayuda, aunque cada capa extra rinde menos que la anterior.
- **Varias cabezas** le ganan a una sola cabeza ancha con los mismos parámetros. La mejora se satura en ~8 cabezas.
- **Un contexto más largo empeoró el resultado.** Solo con los cuentos, el contexto deja de ayudar después de ~32 tokens.

---

## 6. Experimento 2: cómo muestrear

| método | distinct-2 (variedad) | rep-4 (repetición) |
|---|---|---|
| texto humano | 0.984 | 0.000 |
| greedy | 0.256 | 0.653 |
| temperatura 0.8 / 1.5 | 0.972 / 0.999 | 0.000 |
| top-k 40 | 0.969 | ~0.001 |
| **top-p 0.9** | **0.985** | ~0.001 |

![Experimento 2](../results/exp2_sampling_tradeoff.png)

- **Greedy** se queda en ciclos y **una temperatura alta** inventa palabras.
- **Top-p 0.9** iguala la variedad léxica del texto humano sin perder coherencia.

---

## 7. Experimento 3: tamaño del vocabulario

La perplejidad por token **no se puede comparar entre tokenizadores**. Por eso medimos **bits por carácter (BPC)**.

| vocabulario | caracteres por token | perplejidad por token | **BPC** |
|---|---|---|---|
| 1024 | 2.62 | 24.4 | 1.758 |
| 4096 | 3.50 | 62.3 | 1.703 |
| 8192 | 3.88 | 95.1 | **1.692** |
| 16384 | 4.23 | 146.5 | 1.702 |

![Experimento 3](../results/exp3_vocab.png)

- La perplejidad por token **sube 6×**, mientras que la calidad real casi no cambia.
- La curva tiene forma de **U**: el punto óptimo está entre 4096 y 8192 tokens. Con 16384, el modelo sobreajusta.

---

## 8. La configuración elegida

Lo mejor de cada experimento, combinado. Es la arquitectura de todos los modelos que siguen.

| | línea base | elegida | por qué |
|---|---|---|---|
| capas | 6 | **8** | la profundidad fue lo que más ayudó (Experimento 1) |
| cabezas | 8 | 8 | la mejora se satura en ~8 (Experimento 1) |
| ancho | 256 | 256 | sin cambios |
| contexto | 256 | 256 | 64 daba un poco mejor, pero con más datos el modelo podrá usar más contexto, y el playground necesita recordar el prompt |
| vocabulario | 4096 | **8192** | el menor BPC (Experimento 3) |
| parámetros | 5.84M | **8.46M** | |
| muestreo | | **top-p 0.9** | la variedad del texto humano sin perder coherencia (Experimento 2) |

Entrenada solo con los cuentos (`stories_only`), llega a **1.690 BPC**, contra 1.703 de la línea base: apenas **−0.8%**.

Así escribe (top-p 0.9, sin elegir semilla; en cursiva, el comienzo que se le dio):

> *El día estaba soleado, eran las doce del día y había un viento fresco.* Llegamos a Montevideo que pudo llamar a
> aquel cuento, y le hizo cobrar la cabeza de la mesita; algún día, por la calzada de salida, mi abuela no era madre
> del hijita que le había besado una botella de café…
Combinar lo mejor de la arquitectura casi no ayuda. ¿Por qué? Las leyes de escalamiento lo explican.

---

## 9. Leyes de escalamiento: el problema son los datos

- Cómputo de entrenamiento: **C ≈ 6·N·D** (N = parámetros, D = tokens).
- Chinchilla: lo óptimo son **~20 tokens por parámetro**.
- Nuestros cuentos dan **0.25 tokens por parámetro**, 80 veces menos de lo necesario.

![Leyes de escalamiento](../results/scaling_laws.png)

Conclusión: **necesitamos más texto**, no un modelo más grande.

---

## 10. Más datos: preentrenamiento con libros (sección 11)

| modelo | BPC en cuentos | BPC en libros |
|---|---|---|
| `stories_only` (solo cuentos) | 1.690 | 1.937 |
| `pretrained`: entrenado con libros + cuentos (10 pasadas) | 1.543 | 1.575 |
| **`finetuned`: + segunda pasada suave** (mismos datos, 3000 pasos, lr 3× menor) | **1.536** | **1.568** |

![Sección 11](../results/final_models.png)

- **−9.1% de BPC en los cuentos**: la mayor mejora de todo el proyecto.
- El mejor cambio de arquitectura medido hasta ese punto daba ~1%.

Así escribe el modelo con libros + cuentos (mismo comienzo y ajustes que en la configuración elegida: top-p 0.9, sin elegir semilla):

> *…había un viento fresco* y esplendoroso. Era la tarde que Julia la despertó. Julia le había parecido muy interesada. El inglés les esperaba siempre; su
> impaciencia por su fatigada muerte era de una conmoción tan terrible. El coronel se hallaba en la sala…


---

## 11. Experimento 4: un GPT moderno

| variante (5.8M de parámetros) | perplejidad | contra GPT-2 |
|---|---|---|
| estilo GPT-2 (línea base) | 62.3 | - |
| + RoPE | **54.4** | **−12.7%** |
| + RMSNorm | 62.3 | +0.1% |
| + SwiGLU | 63.2 | +1.4% |
| las tres | **54.1** | **−13.2%** |

![Ablación moderna](../results/modern_ablation.png)

- **RoPE** es la mayor mejora de arquitectura del proyecto. RMSNorm es neutro y SwiGLU no ayuda a este tamaño.

**¿Y un contexto más largo?** Dejaría al modelo recordar más del cuento. Solo con cuentos empeoraba (el contexto dejaba
de ayudar a los ~32 tokens). Con los libros lo probamos de nuevo:

| BPC en cuentos · contexto | 256 | 512 | 1024 |
|---|---|---|---|
| posiciones aprendidas | 1.536 | 1.534 | 1.544 |
| **RoPE (moderno)** | 1.509 | 1.500 | **1.494** |

- Con posiciones aprendidas, 1024 no rinde. **Con RoPE, sí: −2.7%** contra 1.536.
- RoPE codifica la **distancia** entre tokens, no la posición absoluta: lo que aprende cerca le sirve lejos.
- Pero RoPE **no extrapola**: el modelo entrenado con 256 tokens se rompe más allá de esa posición.

Así escribe el modelo moderno, contexto 1024 (mismo comienzo y ajustes que en la configuración elegida: top-p 0.9, sin elegir semilla):

> *…había un viento fresco* y esplendoroso. Era la tarde que se la movían muy tarde y pasaba en la pizarra de la mesita; con su júbilo,
> pasaba a la luna, hasta que la madre estaba loca y gozaba de sus caprichos…


---

## 12. Aún más datos y el modelo óptimo de Chinchilla (secciones 13–14)

| modelo | parámetros | tokens de entrenamiento | BPC en cuentos | BPC en libros |
|---|---|---|---|---|
| `big_finetuned` (+ Gutenberg y EPUB) | 8.4M | 87M × 8 pasadas | 1.424 | 1.440 |
| **`chinchilla_finetuned`** (+ Wikipedia) | **17.3M** | **212M × 1.6 pasadas** | **1.381** | **1.411** |

![Curvas de cómputo](../results/compute_curves.png)

- Las dos opciones usan **el mismo cómputo**, ~3.5·10¹⁶ FLOPs.
- Chinchilla propone un modelo **2× más grande**, entrenado con datos casi todos nuevos en lugar de repetir 8 veces los mismos.
- Gana por **3.0%** en los cuentos, como predice la ley, aun a una escala 1000 veces menor que donde se midió.

Así escribe el modelo con Gutenberg y EPUB (mismo comienzo y ajustes que en la configuración elegida: top-p 0.9, sin elegir semilla):

> *…había un viento fresco* con olas y licores a las que olía. No había nada de agradable en el tema; de día, estaba sentado junto a la
> cama. Al despertar, se asomó a la ventana y abrió. Cuando penetró por la habitación le detuvo por un momento…

Así escribe el modelo de Chinchilla, con Wikipedia (mismo comienzo y ajustes que en la configuración elegida: top-p 0.9, sin elegir semilla):

> *…había un viento fresco* con luz, y el sol se había consumido. Se había propuesto poner en movimiento unas cuantas luces y otras tantas
> torres, y ya muy pronto se había juntado con su irradiante cielo blanco…


---

## 13. El recorrido completo

![Todos los modelos](../results/journey.png)
![Qué importó](../results/what_mattered.png)

Los BPC de los cuentos bajaron **18.3%** en total (de 1.690 a 1.381):

| fuente de la mejora | aporte aproximado |
|---|---|
| libros en PDF | ~9% |
| Gutenberg y EPUB | ~5% |
| arquitectura moderna (RoPE) | ~3% |
| Wikipedia con un modelo del tamaño de Chinchilla | ~3% |

---

## 14. El modelo escribiendo

Mejor modelo (`chinchilla`, temperatura 0.8, top-p 0.9). La semilla fue elegida a mano entre 6 y 8 intentos.

> —¿Quién anda ahí? —preguntó la mujer desde la puerta. Nadie respondió. La mujer se adelantó, y los demás se
> quedaron. Entonces, cuando llegaban a la puerta, oyó el ruido de los faroles, y el ruido de la puerta hizo que su
> marido supiera. —¡Qué demonios! —dijo la mujer—. ¡No tengo ni cuenta!

> Llovía sobre el pueblo desde hacía tres días. En la cocina, la abuela, a su lado, sin que pudiera decir cómo, no
> pudo seguirla, pero, al ver a su abuela, salió de la sala y, después de haber dormido, salió corriendo del cuarto.

El modelo maneja bien la **gramática, los diálogos con raya y el tono narrativo**. Todavía le falla la
**coherencia de la historia**: los personajes y los hechos se pierden después de unas pocas frases.

Mismo comienzo, distinto muestreo:

| ajuste | resultado |
|---|---|
| temperatura 0.3 | «El tren se detuvo en la estación, y el tren se detuvo en la estación…» (ciclo) |
| temperatura 1.5 | «…sin inquietarnos cómo superior una píp hija erandida…» (palabras inventadas) |

---

## 15. Conclusiones principales

1. **Primero mide el ruido.** Con ~0.4% de ruido entre semillas, una diferencia menor a ~1% no significa nada.
2. **Compara en bits por carácter**, no en perplejidad por token.
3. **Los datos le ganaron a la arquitectura.** Cada etapa de datos aportó ~9%, ~5% y ~3%; la arquitectura, ~3%.
4. **De los cambios modernos, a este tamaño solo RoPE rinde.** Además hace útil un contexto más largo.
5. **Un contexto largo solo ayuda si hay datos con estructura de largo alcance** y en cantidad suficiente.
6. **Con un cómputo fijo, conviene un modelo más grande con datos nuevos** antes que repetir datos (Chinchilla).
7. **Para muestrear, usa top-p 0.9.**

---

## 16. Limitaciones y trabajo futuro

- La coherencia en textos largos sigue siendo débil: 17M de parámetros es un modelo muy pequeño.
- Solo hay métricas automáticas (BPC, distinct-n). Falta una evaluación humana.
- Siguientes pasos:
  - más texto literario en español;
  - un modelo de ~50–100M de parámetros;
  - una evaluación con lectores.

**¡Gracias!** Preguntas.
