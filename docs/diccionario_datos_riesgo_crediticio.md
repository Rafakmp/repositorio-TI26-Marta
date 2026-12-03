# Diccionario de datos

## Default of Credit Card Clients

**Fuente:** UCI Machine Learning Repository --- *Default of Credit Card
Clients*.\
**Descripción:** conjunto de datos sobre clientes de tarjetas de
crédito, sus características demográficas, el límite de crédito, el
historial de pagos, los estados de cuenta y los pagos realizados.

La muestra analítica conserva los nombres originales de las columnas.
Los importes monetarios están expresados en **dólares taiwaneses
(NT\$)**.

------------------------------------------------------------------------

## 1. Identificación y características del cliente

  -----------------------------------------------------------------------
  Columna                 Tipo de dato / uso      Descripción
  ----------------------- ----------------------- -----------------------
  `ID`                    Identificador           Código único de cada
                                                  registro. Se conserva
                                                  para rastrear clientes,
                                                  pero se excluye de las
                                                  variables utilizadas
                                                  por los modelos.

  `LIMIT_BAL`             Numérica                Límite de crédito
                                                  otorgado al cliente,
                                                  expresado en NT\$.

  `SEX`                   Categórica              Sexo registrado: `1` =
                                                  hombre y `2` = mujer.
                                                  Se trata como
                                                  categoría, no como
                                                  cantidad.

  `EDUCATION`             Categórica              Nivel educativo: `1` =
                                                  posgrado, `2` =
                                                  universidad, `3` =
                                                  secundaria y `4` =
                                                  otros. Los códigos `0`,
                                                  `5` y `6` representan
                                                  valores no
                                                  especificados o
                                                  categorías adicionales
                                                  poco frecuentes.

  `MARRIAGE`              Categórica              Estado civil: `1` =
                                                  casado, `2` = soltero y
                                                  `3` = otros. El código
                                                  `0` representa un valor
                                                  no especificado.

  `AGE`                   Numérica                Edad del cliente,
                                                  expresada en años.
  -----------------------------------------------------------------------

## 2. Historial de pagos

Estas columnas describen el estado de pago o el retraso registrado en
cada mes.

  -----------------------------------------------------------------------
  Columna                 Periodo                 Descripción
  ----------------------- ----------------------- -----------------------
  `PAY_0`                 Septiembre de 2005      Estado de pago más
                                                  reciente registrado. El
                                                  nombre original utiliza
                                                  `0` para esta columna.

  `PAY_2`                 Agosto de 2005          Estado de pago o
                                                  retraso registrado
                                                  durante agosto.

  `PAY_3`                 Julio de 2005           Estado de pago o
                                                  retraso registrado
                                                  durante julio.

  `PAY_4`                 Junio de 2005           Estado de pago o
                                                  retraso registrado
                                                  durante junio.

  `PAY_5`                 Mayo de 2005            Estado de pago o
                                                  retraso registrado
                                                  durante mayo.

  `PAY_6`                 Abril de 2005           Estado de pago o
                                                  retraso registrado
                                                  durante abril.
  -----------------------------------------------------------------------

### Interpretación de los códigos de pago

-   `-2`: no se registró consumo en el periodo.
-   `-1`: pago realizado oportunamente.
-   `0`: uso de crédito revolvente, sin retraso reportado.
-   `1`: un mes de retraso.
-   `2`: dos meses de retraso.
-   Los valores positivos mayores representan una mayor cantidad de
    meses de atraso.

**Importante:** `PAY_0` corresponde a septiembre de 2005. La numeración
de esta columna no sigue la misma secuencia que los sufijos de las
columnas de facturación y pagos.

## 3. Estados de cuenta y saldos

Las columnas `BILL_AMT` representan los importes registrados en los
estados de cuenta mensuales. Los valores están expresados en NT\$.

  -----------------------------------------------------------------------
  Columna                 Periodo                 Descripción
  ----------------------- ----------------------- -----------------------
  `BILL_AMT1`             Septiembre de 2005      Importe registrado en
                                                  el estado de cuenta de
                                                  septiembre.

  `BILL_AMT2`             Agosto de 2005          Importe registrado en
                                                  el estado de cuenta de
                                                  agosto.

  `BILL_AMT3`             Julio de 2005           Importe registrado en
                                                  el estado de cuenta de
                                                  julio.

  `BILL_AMT4`             Junio de 2005           Importe registrado en
                                                  el estado de cuenta de
                                                  junio.

  `BILL_AMT5`             Mayo de 2005            Importe registrado en
                                                  el estado de cuenta de
                                                  mayo.

  `BILL_AMT6`             Abril de 2005           Importe registrado en
                                                  el estado de cuenta de
                                                  abril.
  -----------------------------------------------------------------------

## 4. Pagos realizados por el cliente

Las columnas `PAY_AMT` indican cuánto dinero pagó el cliente en cada
mes. Los importes están expresados en NT\$.

  -----------------------------------------------------------------------
  Columna                 Periodo                 Descripción
  ----------------------- ----------------------- -----------------------
  `PAY_AMT1`              Septiembre de 2005      Monto pagado por el
                                                  cliente durante
                                                  septiembre.

  `PAY_AMT2`              Agosto de 2005          Monto pagado por el
                                                  cliente durante agosto.

  `PAY_AMT3`              Julio de 2005           Monto pagado por el
                                                  cliente durante julio.

  `PAY_AMT4`              Junio de 2005           Monto pagado por el
                                                  cliente durante junio.

  `PAY_AMT5`              Mayo de 2005            Monto pagado por el
                                                  cliente durante mayo.

  `PAY_AMT6`              Abril de 2005           Monto pagado por el
                                                  cliente durante abril.
  -----------------------------------------------------------------------

## 5. Variable objetivo

  ------------------------------------------------------------------------------
  Columna                        Tipo de dato / uso      Descripción
  ------------------------------ ----------------------- -----------------------
  `default.payment.next.month`   Binaria --- objetivo    Indica si el cliente
                                                         incumplió el pago del
                                                         mes siguiente. `0` = no
                                                         se registró
                                                         incumplimiento y `1` =
                                                         sí se registró
                                                         incumplimiento.

  ------------------------------------------------------------------------------

Esta es la variable que el modelo supervisado de clasificación intenta
predecir. Se separa de los predictores y **no debe utilizarse como
variable de entrada**. Tampoco se utiliza para ajustar el modelo GMM, ya
que este realiza agrupamiento no supervisado.

------------------------------------------------------------------------

## 6. Resumen de la secuencia temporal

Los sufijos de las columnas de facturación y pagos corresponden a los
siguientes meses:

  Sufijo   Mes
  -------- --------------------
  `1`      Septiembre de 2005
  `2`      Agosto de 2005
  `3`      Julio de 2005
  `4`      Junio de 2005
  `5`      Mayo de 2005
  `6`      Abril de 2005

Por tanto: - `BILL_AMT1` y `PAY_AMT1` corresponden a septiembre de
2005. - `BILL_AMT6` y `PAY_AMT6` corresponden a abril de 2005. - `PAY_0`
corresponde a septiembre de 2005 y es el estado de pago más reciente.

------------------------------------------------------------------------

## 7. Variables derivadas utilizadas en el proyecto

Además de las columnas originales, durante el preprocesamiento se
construyen variables derivadas para representar mejor algunos
comportamientos financieros.

### Para el modelo GMM

-   **Límite de crédito en escala logarítmica:** transformación de
    `LIMIT_BAL` para reducir el efecto de valores monetarios muy
    grandes.
-   **Facturación media transformada:** resumen de los importes de
    `BILL_AMT1` a `BILL_AMT6`, con transformación logarítmica.
-   **Pagos medios transformados:** resumen de los importes de
    `PAY_AMT1` a `PAY_AMT6`, con transformación logarítmica.
-   **Atraso medio:** promedio de los estados de pago.
-   **Cantidad de meses con atraso:** número de periodos en los que se
    registró mora.
-   **Volatilidad de facturación:** variación de los importes de
    facturación entre meses.
-   **Utilización aproximada del límite:** relación entre los saldos
    facturados y el límite de crédito.
-   **Relación entre pagos y facturación:** comparación entre los montos
    pagados y los importes facturados.

### Para el modelo DQN

El agente de aprendizaje por refuerzo recibe un estado construido a
partir de indicadores como:

-   Límite de crédito en escala logarítmica.
-   Utilización máxima aproximada del límite.
-   Atraso máximo registrado.
-   Cantidad de meses con mora.
-   Relación entre pagos y facturación.
-   Pago realizado en relación con el límite de crédito.
-   Estado acumulado de la cartera, como la proporción de solicitudes
    aprobadas y la mora entre las aprobadas.

Estas variables derivadas son aproximaciones construidas a partir de los
datos disponibles. No equivalen a medidas financieras que no están
presentes en el dataset.

------------------------------------------------------------------------

## 8. Limitaciones de la información disponible

El dataset **no contiene directamente** las siguientes variables:

-   Ingresos mensuales del cliente.
-   Total de deudas u obligaciones externas.
-   Gastos esenciales.
-   Relación deuda-ingreso.
-   Capacidad de pago contractual.
-   Información completa de otros préstamos o entidades financieras.

Por ello, el límite de crédito, los saldos y el historial de pagos
permiten estudiar señales de comportamiento crediticio, pero no
representan una medición completa de la capacidad económica del cliente.

**Nota de interpretación:** una relación o variable derivada calculada
durante el proyecto no debe presentarse como si fuera un dato original
del dataset. Asimismo, una asociación estadística no demuestra por sí
sola que una característica sea la causa del incumplimiento.
