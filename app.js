/* ==========================================================
   CARRERA DE RAÍCES
   BISECCIÓN VS NEWTON-RAPHSON

   PARTE 3.1
   MODELO (MODEL)

   Responsabilidad:
   - Evaluación de funciones
   - Derivadas automáticas
   - Método de Bisección
   - Método de Newton-Raphson
   - Estado de la carrera
========================================================== */

class MathModel {

    constructor() {

        this.functionExpression = "";

        this.compiledFunction = null;

        this.compiledDerivative = null;

        this.tolerance = 0.0001;

        this.maxIterations = 50;

        this.reset();
    }

    /* ==========================================
       REINICIAR ESTADO
    ========================================== */

    reset() {

        this.globalIteration = 0;

        this.finished = false;

        this.winner = null;

        /* ---------- BISECCIÓN ---------- */

        this.bisection = {

            a: 0,
            b: 0,
            c: 0,

            fa: 0,
            fb: 0,
            fc: 0,

            iteration: 0,

            error: Infinity,

            root: null,

            converged: false,

            history: []
        };

        /* ---------- NEWTON ---------- */

        this.newton = {

            x: 0,

            previousX: 0,

            fx: 0,

            dfx: 0,

            iteration: 0,

            error: Infinity,

            root: null,

            converged: false,

            history: []
        };
    }

    /* ==========================================
       CONFIGURACIÓN
    ========================================== */

    configure(
        functionExpression,
        tolerance,
        maxIterations
    ) {

        this.functionExpression = functionExpression;

        this.tolerance = tolerance;

        this.maxIterations = maxIterations;

        try {

            this.compiledFunction =
                math.compile(functionExpression);

            const derivativeExpression =
                math.derivative(
                    functionExpression,
                    "x"
                );

            this.compiledDerivative =
                derivativeExpression.compile();

        }
        catch (error) {

            throw new Error(
                "La función matemática es inválida."
            );
        }
    }

    /* ==========================================
       EVALUAR FUNCIÓN
    ========================================== */

    evaluate(x) {

        return this.compiledFunction.evaluate({
            x
        });
    }

    /* ==========================================
       EVALUAR DERIVADA
    ========================================== */

    evaluateDerivative(x) {

        return this.compiledDerivative.evaluate({
            x
        });
    }

    /* ==========================================
       INICIALIZAR BISECCIÓN
    ========================================== */

    initializeBisection(a, b) {

        const fa = this.evaluate(a);
        const fb = this.evaluate(b);

        if ((fa * fb) >= 0) {

            throw new Error(
                "El intervalo [a,b] no contiene un cambio de signo."
            );
        }

        this.bisection.a = a;
        this.bisection.b = b;

        this.bisection.fa = fa;
        this.bisection.fb = fb;

        this.bisection.iteration = 0;
        this.bisection.error = Infinity;
        this.bisection.root = null;
        this.bisection.converged = false;

        this.bisection.history = [];
    }

    /* ==========================================
       INICIALIZAR NEWTON
    ========================================== */

    initializeNewton(x0) {

        this.newton.x = x0;
        this.newton.previousX = x0;

        this.newton.iteration = 0;
        this.newton.error = Infinity;
        this.newton.root = null;
        this.newton.converged = false;

        this.newton.history = [];
    }

    /* ==========================================
       PASO DE BISECCIÓN
    ========================================== */

    bisectionStep() {

        if (this.bisection.converged) {

            return this.bisection;
        }

        const state = this.bisection;

        const c =
            (state.a + state.b) / 2;

        const fc =
            this.evaluate(c);

        state.c = c;
        state.fc = fc;

        state.iteration++;

        const currentError =
            Math.abs(state.b - state.a) / 2;

        state.error = currentError;

        state.history.push({

            iteration: state.iteration,

            a: state.a,
            b: state.b,
            c: c,

            fa: state.fa,
            fb: state.fb,
            fc: fc,

            error: currentError
        });

        /* ==================================
           CRITERIO DE PARO
        ================================== */

        if (
            Math.abs(fc) < this.tolerance ||
            currentError < this.tolerance
        ) {

            state.root = c;
            state.converged = true;

            return state;
        }

        /* ==================================
           CAMBIO DE SIGNO

           IMPORTANTE:
           f(a) * f(c) < 0
        ================================== */

        if ((state.fa * fc) < 0) {

            state.b = c;
            state.fb = fc;
        }
        else {

            state.a = c;
            state.fa = fc;
        }

        return state;
    }

    /* ==========================================
       PASO DE NEWTON
    ========================================== */

    newtonStep() {

        if (this.newton.converged) {

            return this.newton;
        }

        const state = this.newton;

        const x = state.x;

        const fx =
            this.evaluate(x);

        const dfx =
            this.evaluateDerivative(x);

        if (Math.abs(dfx) < 1e-12) {

            throw new Error(
                "La derivada es demasiado cercana a cero."
            );
        }

        const nextX =
            x - (fx / dfx);

        const error =
            Math.abs(nextX - x);

        state.previousX = x;

        state.x = nextX;

        state.fx = fx;
        state.dfx = dfx;

        state.error = error;

        state.iteration++;

        state.history.push({

            iteration: state.iteration,

            x: x,

            fx: fx,

            dfx: dfx,

            nextX: nextX,

            error: error
        });

        /* ==========================
           CONVERGENCIA
        ========================== */

        if (
            Math.abs(fx) < this.tolerance ||
            error < this.tolerance
        ) {

            state.root = nextX;

            state.converged = true;

            return state;
        }

        return state;
    }

    /* ==========================================
       OBTENER DATOS PARA LA GRÁFICA
    ========================================== */

    generateFunctionPoints(
        minX = -10,
        maxX = 10,
        samples = 300
    ) {

        const points = [];

        const step =
            (maxX - minX) / samples;

        for (
            let x = minX;
            x <= maxX;
            x += step
        ) {

            try {

                const y =
                    this.evaluate(x);

                if (
                    Number.isFinite(y)
                ) {

                    points.push({
                        x,
                        y
                    });
                }

            }
            catch {

            }
        }

        return points;
    }

    /* ==========================================
       TANGENTE DE NEWTON
    ========================================== */

    getNewtonTangentData() {

        const x0 =
            this.newton.previousX;

        const fx =
            this.evaluate(x0);

        const dfx =
            this.evaluateDerivative(x0);

        const tangentPoints = [];

        const start =
            x0 - 3;

        const end =
            x0 + 3;

        const step =
            (end - start) / 50;

        for (
            let x = start;
            x <= end;
            x += step
        ) {

            const y =
                fx +
                dfx * (x - x0);

            tangentPoints.push({
                x,
                y
            });
        }

        return tangentPoints;
    }

    /* ==========================================
       PORCENTAJE DE AVANCE
    ========================================== */

    getBisectionProgress() {

        return Math.min(
            (
                this.bisection.iteration /
                this.maxIterations
            ) * 100,
            100
        );
    }

    getNewtonProgress() {

        return Math.min(
            (
                this.newton.iteration /
                this.maxIterations
            ) * 100,
            100
        );
    }

    /* ==========================================
       GANADOR
    ========================================== */

   determineWinner() {

    if (this.winner !== null) {
        return this.winner;
    }

    if (
        this.bisection.converged &&
        !this.newton.converged
    ) {
        this.winner = "Bisección";
        return this.winner;
    }

    if (
        this.newton.converged &&
        !this.bisection.converged
    ) {
        this.winner = "Newton-Raphson";
        return this.winner;
    }

    return null;
}

    /* ==========================================
       FINALIZACIÓN
    ========================================== */

    checkRaceFinished() {

        const bDone =
            this.bisection.converged;

        const nDone =
            this.newton.converged;

        const bLimit =
            this.bisection.iteration >=
            this.maxIterations;

        const nLimit =
            this.newton.iteration >=
            this.maxIterations;

        return (
            (bDone || bLimit) &&
            (nDone || nLimit)
        );
    }
}
/* ==========================================================
   PARTE 3.2
   VIEW (VISTA)

   Responsabilidad:
   - Manipulación del DOM
   - Renderizado Chart.js
   - Actualización de Logs
   - Barras de progreso
   - Estadísticas
   - SweetAlert2
   - Confetti
========================================================== */

class ChartView {

    constructor() {

        this.chart = null;

        this.initializeDOMReferences();

        this.createChart();
    }

    /* ==========================================
       REFERENCIAS DOM
    ========================================== */

    initializeDOMReferences() {

        this.functionInput =
            document.getElementById("functionInput");

        this.aInput =
            document.getElementById("aInput");

        this.bInput =
            document.getElementById("bInput");

        this.x0Input =
            document.getElementById("x0Input");

        this.toleranceInput =
            document.getElementById("toleranceInput");

        this.maxIterationsInput =
            document.getElementById("maxIterationsInput");

        this.startBtn =
            document.getElementById("startBtn");

        this.resetBtn =
            document.getElementById("resetBtn");

        this.globalIteration =
            document.getElementById("globalIteration");

        this.winnerLabel =
            document.getElementById("winnerLabel");

        this.rootLabel =
            document.getElementById("rootLabel");

        this.bisectionIterations =
            document.getElementById("bisectionIterations");

        this.newtonIterations =
            document.getElementById("newtonIterations");

        this.bisectionError =
            document.getElementById("bisectionError");

        this.newtonError =
            document.getElementById("newtonError");

        this.bisectionLog =
            document.getElementById("bisectionLog");

        this.newtonLog =
            document.getElementById("newtonLog");

        this.bisectionProgress =
            document.getElementById("bisectionProgress");

        this.newtonProgress =
            document.getElementById("newtonProgress");

        this.bisectionPercent =
            document.getElementById("bisectionPercent");

        this.newtonPercent =
            document.getElementById("newtonPercent");
        
        this.presetSelect =
            document.getElementById("presetSelect");

        this.loadPresetBtn =
             document.getElementById("loadPresetBtn");

        this.guideBtn =
            document.getElementById("guideBtn");
    }

    /* ==========================================
       CREAR CHART
    ========================================== */

    createChart() {

        const ctx =
            document
                .getElementById("functionChart")
                .getContext("2d");

        this.chart =
            new Chart(ctx, {

                type: "scatter",

                data: {

                    datasets: [

                        /* FUNCIÓN */

                        {
                            label: "f(x)",

                            data: [],

                            showLine: true,

                            borderWidth: 3,

                            borderColor:
                                "#ffffff",

                            pointRadius: 0,

                            tension: 0
                        },

                        /* PUNTOS BISECCIÓN */

                        {
                            label: "Bisección",

                            data: [],

                            backgroundColor:
                                "#00F3FF",

                            borderColor:
                                "#00F3FF",

                            pointRadius: 8,

                            pointHoverRadius: 10
                        },

                        /* NEWTON */

                        {
                            label: "Newton",

                            data: [],

                            backgroundColor:
                                "#FF003C",

                            borderColor:
                                "#FF003C",

                            pointRadius: 8,

                            pointHoverRadius: 10
                        },

                        /* TANGENTE */

                        {
                            label: "Tangente",

                            data: [],

                            showLine: true,

                            borderWidth: 2,

                            borderDash: [10, 5],

                            borderColor:
                                "#FF7BA5",

                            pointRadius: 0
                        }
                    ]
                },

                options: {

                    responsive: true,

                    maintainAspectRatio: false,

                    animation: {

                        duration: 400
                    },

                    plugins: {

                        legend: {

                            labels: {

                                color: "#FFFFFF"
                            }
                        }
                    },

                    scales: {

                        x: {

                            ticks: {

                                color: "#FFFFFF"
                            },

                            grid: {

                                color:
                                    "rgba(255,255,255,.08)"
                            }
                        },

                        y: {

                            ticks: {

                                color: "#FFFFFF"
                            },

                            grid: {

                                color:
                                    "rgba(255,255,255,.08)"
                            }
                        }
                    }
                }
            });
    }

    /* ==========================================
       DIBUJAR FUNCIÓN
    ========================================== */

    drawFunction(points) {

        this.chart.data.datasets[0].data =
            points;

        this.chart.update();
    }

    /* ==========================================
       ACTUALIZAR BISECCIÓN
    ========================================== */

    updateBisectionPoint(x, y) {

        this.chart.data.datasets[1].data = [

            {
                x,
                y
            }
        ];

        this.chart.update();
    }

    /* ==========================================
       ACTUALIZAR NEWTON
    ========================================== */

    updateNewtonPoint(x, y) {

        this.chart.data.datasets[2].data = [

            {
                x,
                y
            }
        ];

        this.chart.update();
    }

    /* ==========================================
       ACTUALIZAR TANGENTE
    ========================================== */

    updateNewtonTangent(points) {

        this.chart.data.datasets[3].data =
            points;

        this.chart.update();
    }

    /* ==========================================
       LIMPIAR TANGENTE
    ========================================== */

    clearTangent() {

        this.chart.data.datasets[3].data = [];

        this.chart.update();
    }

    /* ==========================================
       ESTADÍSTICAS BISECCIÓN
    ========================================== */

    updateBisectionStats(state) {

        this.bisectionIterations.textContent =
            state.iteration;

        this.bisectionError.textContent =
            Number(state.error)
                .toExponential(3);
    }

    /* ==========================================
       ESTADÍSTICAS NEWTON
    ========================================== */

    updateNewtonStats(state) {

        this.newtonIterations.textContent =
            state.iteration;

        this.newtonError.textContent =
            Number(state.error)
                .toExponential(3);
    }

    /* ==========================================
       ITERACIÓN GLOBAL
    ========================================== */

    updateGlobalIteration(value) {

        this.globalIteration.textContent =
            value;
    }

    /* ==========================================
       BARRAS DE PROGRESO
    ========================================== */

    updateProgressBars(
        bisectionProgress,
        newtonProgress
    ) {

        const b =
            bisectionProgress.toFixed(0);

        const n =
            newtonProgress.toFixed(0);

        this.bisectionProgress.style.width =
            `${b}%`;

        this.newtonProgress.style.width =
            `${n}%`;

        this.bisectionPercent.textContent =
            `${b}%`;

        this.newtonPercent.textContent =
            `${n}%`;
    }

    /* ==========================================
       LOG BISECCIÓN
    ========================================== */

    appendBisectionLog(text) {

        const div =
            document.createElement("div");

        div.className =
            "log-entry log-bisection";

        div.innerHTML = text;

        this.bisectionLog.prepend(div);
    }

    /* ==========================================
       LOG NEWTON
    ========================================== */

    appendNewtonLog(text) {

        const div =
            document.createElement("div");

        div.className =
            "log-entry log-newton";

        div.innerHTML = text;

        this.newtonLog.prepend(div);
    }

    /* ==========================================
       LIMPIAR LOGS
    ========================================== */

    clearLogs() {

        this.bisectionLog.innerHTML = "";

        this.newtonLog.innerHTML = "";
    }

    /* ==========================================
       MOSTRAR GANADOR
    ========================================== */

    showWinner(
        winner,
        root
    ) {

        this.winnerLabel.textContent =
            winner;

        this.rootLabel.textContent =
            Number(root).toFixed(8);

        this.launchConfetti();

        Swal.fire({

            title: "¡Raíz Encontrada!",

            html:
                `
                <b>${winner}</b>
                encontró la raíz primero.<br><br>
                <span style="font-size:18px">
                x = ${root.toFixed(8)}
                </span>
                `,

            icon: "success",

            background: "#232338",

            color: "#ffffff",

            confirmButtonText:
                "Continuar"
        });
    }

    /* ==========================================
       CONFETTI
    ========================================== */

    launchConfetti() {

        confetti({

            particleCount: 250,

            spread: 120,

            origin: {

                y: 0.6
            }
        });
    }

    /* ==========================================
       ERROR SWEETALERT
    ========================================== */

    showError(message) {

        Swal.fire({

            icon: "error",

            title: "Error",

            text: message,

            background: "#232338",

            color: "#ffffff"
        });
    }

    /* ==========================================
       ALERTA INFO
    ========================================== */

    showInfo(message) {

        Swal.fire({

            icon: "info",

            title: "Información",

            text: message,

            background: "#232338",

            color: "#ffffff"
        });
    }

    /* ==========================================
       GUIA DE USO
    ========================================== */

    showGuide() {

        Swal.fire({

            title: "Guía rápida de uso",

            html:
                `
                <div class="guide-modal">
                    <div class="guide-modal-step">
                        <span>1</span>
                        <div>
                            <b>Prepara los datos</b>
                            <p>Escribe la función f(x), el intervalo [a, b], el valor inicial x0, la tolerancia y el máximo de iteraciones.</p>
                        </div>
                    </div>

                    <div class="guide-modal-step">
                        <span>2</span>
                        <div>
                            <b>Usa un caso de prueba</b>
                            <p>Si quieres empezar rápido, selecciona un caso y presiona Cargar Caso. El programa llenará los valores automáticamente.</p>
                        </div>
                    </div>

                    <div class="guide-modal-step">
                        <span>3</span>
                        <div>
                            <b>Inicia la carrera</b>
                            <p>Presiona Iniciar Carrera para ver cómo Bisección y Newton-Raphson buscan la raíz en tiempo real.</p>
                        </div>
                    </div>

                    <div class="guide-modal-step">
                        <span>4</span>
                        <div>
                            <b>Lee los resultados</b>
                            <p>La línea blanca es la función, el punto cyan representa Bisección y el punto rojo representa Newton-Raphson.</p>
                        </div>
                    </div>

                    <div class="guide-modal-note">
                        <i class="bi bi-check-circle-fill"></i>
                        Consejo: para Bisección, f(a) y f(b) deben tener signos diferentes.
                    </div>
                </div>
                `,

            width: 760,

            confirmButtonText:
                "Entendido",

            background: "#232338",

            color: "#ffffff"
        });
    }

    /* ==========================================
       RESETEAR PANEL
    ========================================== */

    resetUI() {

        this.clearLogs();

        this.winnerLabel.textContent =
            "Sin iniciar";

        this.rootLabel.textContent =
            "---";

        this.globalIteration.textContent =
            "0";

        this.bisectionIterations.textContent =
            "0";

        this.newtonIterations.textContent =
            "0";

        this.bisectionError.textContent =
            "---";

        this.newtonError.textContent =
            "---";

        this.bisectionProgress.style.width =
            "0%";

        this.newtonProgress.style.width =
            "0%";

        this.bisectionPercent.textContent =
            "0%";

        this.newtonPercent.textContent =
            "0%";

        /* limpiar datasets */

        this.chart.data.datasets[1].data = [];
        this.chart.data.datasets[2].data = [];
        this.chart.data.datasets[3].data = [];

        this.chart.update();
    }
}
/* ==========================================================
   PARTE 3.3
   CONTROLLER (CONTROLADOR)

   Conecta:
   - Modelo
   - Vista
   - Eventos UI
   - Carrera en tiempo real
========================================================== */

class RaceController {

    constructor(model, view) {

        this.model = model;
        this.view = view;

        this.bisectionTimer = null;
        this.newtonTimer = null;

        this.raceStarted = false;

        this.bindEvents();
    }

    /* ==========================================
       EVENTOS
    ========================================== */

    bindEvents() {

        this.view.startBtn.addEventListener(
            "click",
            () => this.startRace()
        );

        this.view.resetBtn.addEventListener(
            "click",
            () => this.resetRace()
        );

        this.view.loadPresetBtn.addEventListener(
            "click",
            () => this.loadPreset()
        );

        this.view.guideBtn.addEventListener(
            "click",
            () => this.view.showGuide()
        );
    }

    /* ==========================================
       INICIAR CARRERA
    ========================================== */

    startRace() {

        if (this.raceStarted) {
            return;
        }

        try {

            const functionExpression =
                this.view.functionInput.value.trim();

            const a =
                parseFloat(
                    this.view.aInput.value
                );

            const b =
                parseFloat(
                    this.view.bInput.value
                );

            const x0 =
                parseFloat(
                    this.view.x0Input.value
                );

            const tolerance =
                parseFloat(
                    this.view.toleranceInput.value
                );

            const maxIterations =
                parseInt(
                    this.view.maxIterationsInput.value
                );

            if (!functionExpression) {

                throw new Error(
                    "Ingresa una función."
                );
            }

            if (isNaN(a) || isNaN(b)) {

                throw new Error(
                    "Intervalo inválido."
                );
            }

            if (isNaN(x0)) {

                throw new Error(
                    "x0 inválido."
                );
            }

            this.model.reset();

            this.model.configure(
                functionExpression,
                tolerance,
                maxIterations
            );

            this.model.initializeBisection(
                a,
                b
            );

            this.model.initializeNewton(
                x0
            );

            this.view.resetUI();

            const points =
                this.model.generateFunctionPoints(
                    Math.min(a, x0) - 5,
                    Math.max(b, x0) + 5,
                    500
                );

            this.view.drawFunction(
                points
            );

            this.raceStarted = true;

            this.startBisectionLoop();

            this.startNewtonLoop();

        }
        catch (error) {

            this.view.showError(
                error.message
            );
        }
    }

    /* ==========================================
       LOOP BISECCIÓN
    ========================================== */

    startBisectionLoop() {

        this.bisectionTimer =
            setInterval(() => {

                try {

                    if (
                        this.model.bisection.converged
                    ) {

                        clearInterval(
                            this.bisectionTimer
                        );

                        return;
                    }

                    if (
                        this.model.bisection.iteration >=
                        this.model.maxIterations
                    ) {

                        clearInterval(
                            this.bisectionTimer
                        );

                        return;
                    }

                    const state =
                        this.model.bisectionStep();

                    const y =
                        this.model.evaluate(
                            state.c
                        );

                    this.view.updateBisectionPoint(
                        state.c,
                        y
                    );

                    this.view.updateBisectionStats(
                        state
                    );

                    this.view.appendBisectionLog(
                        `
                        <b>Iteración ${state.iteration}</b><br>
                        c = ${state.c.toFixed(8)}<br>
                        error = ${state.error.toExponential(3)}
                        `
                    );

                    this.updateGlobalState();

                }
                catch (error) {

                    clearInterval(
                        this.bisectionTimer
                    );

                    this.view.showError(
                        error.message
                    );
                }

            }, 700);
    }

    /* ==========================================
       LOOP NEWTON
    ========================================== */

    startNewtonLoop() {

        this.newtonTimer =
            setInterval(() => {

                try {

                    if (
                        this.model.newton.converged
                    ) {

                        clearInterval(
                            this.newtonTimer
                        );

                        return;
                    }

                    if (
                        this.model.newton.iteration >=
                        this.model.maxIterations
                    ) {

                        clearInterval(
                            this.newtonTimer
                        );

                        return;
                    }

                    const state =
                        this.model.newtonStep();

                    const y =
                        this.model.evaluate(
                            state.x
                        );

                    this.view.updateNewtonPoint(
                        state.x,
                        y
                    );

                    const tangent =
                        this.model.getNewtonTangentData();

                    this.view.updateNewtonTangent(
                        tangent
                    );

                    this.view.updateNewtonStats(
                        state
                    );

                    this.view.appendNewtonLog(
                        `
                        <b>Iteración ${state.iteration}</b><br>
                        x = ${state.x.toFixed(8)}<br>
                        error = ${state.error.toExponential(3)}
                        `
                    );

                    this.updateGlobalState();

                }
                catch (error) {

                    clearInterval(
                        this.newtonTimer
                    );

                    this.view.showError(
                        error.message
                    );
                }

            }, 700);
    }

    /* ==========================================
       ACTUALIZACIÓN GLOBAL
    ========================================== */

    updateGlobalState() {

        this.model.globalIteration++;

        this.view.updateGlobalIteration(
            this.model.globalIteration
        );

        this.view.updateProgressBars(
            this.model.getBisectionProgress(),
            this.model.getNewtonProgress()
        );

        this.detectWinner();
    }

/* ==========================================
   DETECTAR GANADOR
========================================== */

detectWinner() {

    if (
        this.model.winner !== null
    ) {

        return;
    }

    const winner =
        this.model.determineWinner();

    if (!winner) {

        return;
    }

    let root = null;

    if (
        winner === "Bisección"
    ) {

        root =
            this.model.bisection.root;
    }
    else {

        root =
            this.model.newton.root;
    }

    this.view.showWinner(
        winner,
        root
    );

    clearInterval(
        this.bisectionTimer
    );

    clearInterval(
        this.newtonTimer
    );

    this.raceStarted = false;
}

/* ==========================================
   CASOS PREDEFINIDOS
========================================== */

loadPreset() {

    const selected =
        this.view.presetSelect.value;

    if (!selected) {

        this.view.showInfo(
            "Selecciona un caso de prueba."
        );

        return;
    }

    const presets = {

        clasico: {

            name: "El Clásico",

            f: "x^2 - 4",

            a: 1,
            b: 4,

            x0: 3,

            tol: 0.0001
        },

        trascendente: {

            name: "Función Trascendente",

            f: "exp(-x) - x",

            a: 0,
            b: 1,

            x0: 0,

            tol: 0.0001
        },

        rapida: {

            name: "Superioridad de Newton",

            f: "x^3 - 20",

            a: 2,
            b: 4,

            x0: 4,

            tol: 0.00001
        },

        trampa: {

            name: "La Trampa",

            f: "atan(x)",

            a: -1,
            b: 2,

            x0: 1.5,

            tol: 0.001
        }
    };

    const preset =
        presets[selected];

    this.view.functionInput.value =
        preset.f;

    this.view.aInput.value =
        preset.a;

    this.view.bInput.value =
        preset.b;

    this.view.x0Input.value =
        preset.x0;

    this.view.toleranceInput.value =
        preset.tol;

    Swal.fire({

        title: preset.name,

        html: `
            <b>Función:</b> ${preset.f}<br>
            <b>Intervalo:</b> [${preset.a}, ${preset.b}]<br>
            <b>x₀:</b> ${preset.x0}<br>
            <b>Tolerancia:</b> ${preset.tol}
        `,

        icon: "success",

        background: "#232338",

        color: "#ffffff"
    });
}

/* ==========================================
   REINICIAR
========================================== */

resetRace() {

    clearInterval(
        this.bisectionTimer
    );

    clearInterval(
        this.newtonTimer
    );

    this.model.reset();

    this.view.resetUI();

    this.raceStarted = false;
    }
}

/* ==========================================================
   INICIALIZACIÓN DEL SISTEMA
========================================================== */

document.addEventListener(
    "DOMContentLoaded",
    () => {

        const model =
            new MathModel();

        const view =
            new ChartView();

        new RaceController(
            model,
            view
        );
    }
);
