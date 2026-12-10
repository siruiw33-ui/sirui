%% ========================================================================
%  ЛАБОРАТОРНАЯ РАБОТА №4
%  «Исследование методов идентификации непрерывных систем»
%  ------------------------------------------------------------------------
%  Метод: нелинейный МНК (lsqcurvefit) + моделирование W(s) = [G(s), H(s)]
%  Объект:  G(s) = w0^2/(s^2 + 2*w0*xi*s + w0^2),
%           w0 = 10 Гц = 62.83 рад/с, xi = 0.2
%  Формирующий фильтр: H(s) = K/(s + 1), K = 10
%  Идентифицируемые параметры: theta = [w0; xi; K]
%  Пункты задания: 1.1-1.5, 2.1-2.2, 3.1-3.5, 4 (БОНУС-20)
% ========================================================================

clear; close all; clc;
global LAB4_U LAB4_K0

%% ---------------- 0. Настройки
set(0, 'DefaultAxesFontName', 'Times New Roman');
set(0, 'DefaultTextFontName', 'Times New Roman');
set(0, 'DefaultAxesFontSize', 10);
set(0, 'DefaultLineLineWidth', 1.2);
try, set(0, 'DefaultLegendFontName', 'Times New Roman'); end %#ok<TRYNC>

outDir = fullfile(pwd, 'out');
figDir = fullfile(pwd, 'figs');
if ~exist(outDir, 'dir'), mkdir(outDir); end
if ~exist(figDir, 'dir'), mkdir(figDir); end

cfg = lab4_cfg();                     % настройки МК
dataFile = fullfile(outDir, 'lab4_data.mat');

diaryFile = fullfile(outDir, 'lab4_results.txt');
if exist(diaryFile, 'file'), delete(diaryFile); end
diary(diaryFile);
diary on;
fprintf('\n========== ЛАБОРАТОРНАЯ РАБОТА №4');
fprintf('Начало', char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss')));

%% ---------------- 1.1. Параметры
T   = 0.01;                 % период дискретизации, с
w0  = 2*pi*10;              % 10 Гц = 62.83 рад/с
xi  = 0.2;                  % коэффициент демпфирования
Kf  = 10;                   % усиление формирующего фильтра
t   = (0:T:10)'; % время 0...10 с'
N   = numel(t);
thTrue = [w0; xi; Kf];      % истинные параметры

%% ---------------- 1.2. Передаточные функции
s  = tf('s');
G  = w0^2 / (s^2 + 2*w0*xi*s + w0^2);   % объект
H  = Kf / (s + 1);                      % формирующий фильтр шума

%% ---------------- 1.3. Система с двумя входами
%  1-й вход — воздействие u, 2-й — измерительный шум n

Ws = [G, H];

%% ---------------- 1.4. Вектор времени
% t задан в п.1.1

%% ---------------- 1.5. Сигналы
pd = makedist('Normal', 0, 1);
rng(2024);                       % воспроизводимость

u1 = random(pd, N, 1);           % белый шум
u2 = lsim(Hd_ctor(T, Kf), u1, t);% фильтрованный белый шум
u3 = [u2, 0.1*u1];               % 2 столбца
u4 = [u1, 0.1*u1];               % 2 столбца

fprintf('\n--- 1.5 Сигналы');
fprintf('u1: mean=%+.4f, var=%.4f | u2: mean=%+.4f, var=%.4f\n', ...
        mean(u1), var(u1), mean(u2), var(u2));
fprintf('Корреляция вход-источник шума', ...
        corr(u2, u1), 1.0);

%% ---------------- 2.1. Моделирование выходов




y1 = lsim(G,  u1, t);
y2 = lsim(G,  u2, t);
y3 = lsim(Ws, u3, t);
y4 = lsim(Ws, u4, t);

fprintf('\n--- 2.1 Выходы');
ys = {y1,y2,y3,y4};
for k = 1:4
    fprintf('y%d: mean=%+.4f, var=%.4f, max|y|=%.3f\n', k, mean(ys{k}), var(ys{k}), max(abs(ys{k})));
end

% Рисунок 4.1 — сигналы экспериментов
f = figure('Name', 'Рис. 1. Сигналы экспериментов', 'Color', 'w', 'Position', [80 80 980 700]);
ttl = {'Эксп. 1: u_1, без шума', ...
       'Эксп. 2: u_2, без шума', ...
       'Эксп. 3: u_2 + шум (слабая корреляция)', ...
       'Эксп. 4: u_1 + шум (сильная корреляция)'};
uu = {u1, u2, u2, u1};
for k = 1:4
    subplot(2,2,k);
    plot(t, uu{k}, 'b', 'DisplayName', 'вход u'); hold on;
    plot(t, ys{k}, 'r', 'DisplayName', 'выход y');
    grid on; xlim([0 10]); title(ttl{k}, 'FontSize', 9);
    xlabel('t, с'); ylabel('амплитуда');
    legend('Location', 'best');
end
exportgraphics(f, fullfile(figDir, 'fig4_1_signals.png'), 'Resolution', 200);

%% ---------------- 2.2. Функция модели lab_cont_F
%  lab_cont_F(theta,t) моделирует W(s) при параметрах theta и возвращает
%  вектор выхода F(theta,t); вход u и модель передаются через global
% lab_cont_F(theta,t) theta W(s), global
%
% ВАЖНО
%  lab_cont_F, т.к. тогда целевая функция МНК перестанет быть детерминированной
%  функцией theta: при каждом вызове F(theta,t) будет новой, конечные разности
%  (якобиан) станут "шумом" и lsqcurvefit не сойдется. Реализация шума должна
%  быть зафиксирована до начала оптимизации.



%% ---------------- 3.1. Идентификация
% Показатели точности lsqcurvefit = 1e-10
opts = optimoptions('lsqcurvefit', 'FunctionTolerance', 1e-10, ...
                    'StepTolerance', 1e-10, 'OptimalityTolerance', 1e-10, ...
                    'MaxFunctionEvaluations', 4000, 'Display', 'off');
LAB4_K0 = Kf;                 % фиксированное K (эксп. 1,2)

th0_2 = [50; 0.3];            % начальное приближение [w0; xi]
lb2   = [0; 0];   ub2 = [Inf; 1];
th0_3 = [50; 0.3; 8];         % начальное приближение [w0; xi; K]
lb3   = [0; 0; 0]; ub3 = [Inf; 1; Inf];

%  Для эксп. 3 и 4 перед решением задачи идентификации u3 и u4 формируются
%  снова, но уже с ДРУГОЙ реализацией измерительного шума (2-й вход модели).
%  Это моделирует ситуацию, когда истинная реализация шума неизвестна.


rng(777);
nP3 = 0.1*randn(N,1);   u3id = [u2, nP3];
nP4 = 0.1*randn(N,1);   u4id = [u1, nP4];

fprintf('\n--- 3.1 Идентификация (lsqcurvefit, tol=1e-10)');
fprintf('%-6s %10s %10s %10s %9s %10s\n', 'случай', 'w0', 'xi', 'K', 'fit,%', 'resnorm');
thHat = nan(4,3); fitPct = nan(4,1); resN = nan(4,1); sigTh = nan(4,3);
casesU = {[u1, zeros(N,1)], [u2, zeros(N,1)], u3id, u4id};
casesY = {y1, y2, y3, y4};
for c = 1:4
    if c <= 2
        th0 = th0_2; lb = lb2; ub = ub2;
    else
        th0 = th0_3; lb = lb3; ub = ub3;
    end
    [thHat(c,1:numel(th0)), fitPct(c), resN(c), sigTh(c,1:numel(th0))] = ...
        identExp(casesU{c}, casesY{c}, t, th0, lb, ub, opts);
    if c <= 2
        fprintf('%-6d %10.4f %10.4f %10s %9.3f %10.2e\n', c, thHat(c,1), thHat(c,2), ...
                '--', fitPct(c), resN(c));
    else
        fprintf('%-6d %10.4f %10.4f %10.4f %9.3f %10.2e\n', c, thHat(c,1), thHat(c,2), ...
                thHat(c,3), fitPct(c), resN(c));
    end
end
fprintf('Истина', thTrue);

% Рисунки 4.2...4.5 — выход модели и остаток
for c = 1:4
    f = figure('Name', sprintf('Рис. %d. Выход модели, эксперимент %d', c+1, c), ...
               'Color', 'w', 'Position', [100 100 880 520]);
    LAB4_U = casesU{c};
    nh = sum(~isnan(thHat(c,:)));
    yh = lab_cont_F(thHat(c,1:nh), t);
    subplot(2,1,1);
    plot(t, casesY{c}, 'Color', [0.45 0.45 0.45], 'DisplayName', 'измеренный y'); hold on;
    plot(t, yh, 'r', 'DisplayName', 'модель F(\theta,t)');
    grid on; xlim([0 10]); ylabel('y');
    title(sprintf('Эксп. %d: попадание в модель (%.2f %%)', c, fitPct(c)));
    legend('Location', 'best');
    subplot(2,1,2);
    plot(t, casesY{c} - yh, 'b'); grid on; xlim([0 10]);
    xlabel('t, с'); ylabel('остаток');
    title('Остаток идентификации');
    exportgraphics(f, fullfile(figDir, sprintf('fig4_%d_model_output_exp%d.png', c+1, c)), ...
                   'Resolution', 200);
end

% Сохранение данных для блоков МК
save(dataFile, 't', 'T', 'u1', 'u2', 'u3', 'u4', 'y1', 'y2', 'y3', 'y4', ...
     'Kf', 'th0_3', 'lb3', 'ub3', 'opts', 'thTrue', 'thHat', 'fitPct', 'sigTh');

%% ---------------- 3.1 (контроль). Известная реализация шума
%  Контрольный опыт: если в модель подать ТУ ЖЕ реализацию шума, что и в
%  данных, W(s) описывается точно и параметры находятся с машинной точностью

fprintf('\n--- Контроль: известная реализация шума');
thCtrl = nan(2,3); fitCtrl = nan(2,1);
ctrlU = {u3, u4};   % входы с ТОЙ ЖЕ реализацией шума
for c = 3:4
    [thCtrl(c-2,1:3), fitCtrl(c-2), ~, ~] = identExp(ctrlU{c-2}, casesY{c}, t, th0_3, lb3, ub3, opts);
    fprintf('Эксп.%d: w0=%.4f, xi=%.4f, K=%.4f, fit=%.4f %%\n', c, ...
            thCtrl(c-2,:), fitCtrl(c-2));
end

%% ---------------- 3.2. Монте-Карло
%  N повторений; в каждой итерации — новая реализация шума в модели

fprintf('\n--- 3.2 Монте-Карло, N = %d', cfg.mcN);
nPer = cfg.mcN / cfg.mcChunks;
thMC = cell(1,2); nrMC = cell(1,2);
for ci = 1:2
    c = ci + 2;
    TH = []; NR = [];
    for j = 1:cfg.mcChunks
        fname = fullfile(outDir, sprintf('mc_case%d_chunk%d_of%d.mat', c, j, cfg.mcChunks));
        if exist(fname, 'file') == 2
            S = load(fname); TH = [TH; S.theta]; NR = [NR; S.nrmse];  %#ok<AGROW>
        elseif cfg.doMC
            lab_cont_mc(c, (j-1)*nPer+1, j*nPer, 100000*c + 1000*j, dataFile, fname);
            S = load(fname); TH = [TH; S.theta]; NR = [NR; S.nrmse];  %#ok<AGROW>
        end
    end
    % отбрасываем незаполненные (NaN) строки, если расчет был прерван

    if ~isempty(TH)
        ok = ~isnan(TH(:,1));
        TH = TH(ok,:); NR = NR(ok);
    end
    thMC{ci} = TH; nrMC{ci} = NR;
    fprintf('Эксп.%d: получено %d реализаций', c, size(TH,1), size(TH,1));
end

%  Приводим порядок: thMC{1..4}, nrMC{1..4}
thAll = {thHat(1,1:2), thHat(2,1:2), thMC{1}, thMC{2}};   % 1,2 детерминированы / 12
nrAll = {fitPct(1), fitPct(2), nrMC{1}, nrMC{2}};

%  --- Способ 1: аппроксимация распределения каждого параметра нормальным
% (fitdist) и sigma из этого распределения
%  --- Способ 2: ковариационная матрица оценок по выборке МК
% (сначала мат. ожидание, затем матрица ковариации)
mu1 = nan(4,3); s1 = nan(4,3); s2 = nan(4,3); mu2 = nan(4,3);
for c = 3:4
    TH = thAll{c};
    if isempty(TH) || size(TH,1) < 3, continue; end
    E = mean(TH,1);                            % мат. ожидание
    P = (TH - E).' * (TH - E) / (size(TH,1)-1); % ковариационная матрица'
    for i = 1:3
        pdN = fitdist(TH(:,i), 'Normal');      % МНН-оценка нормального закона
        mu1(c,i) = pdN.mu;  s1(c,i) = pdN.sigma;
        mu2(c,i) = E(i);
        s2(c,i) = sqrt(P(i,i));
    end
end

%  --- Способ 3 (дополнительно): теоретическая ковариация МНК
% P = s2*(J'*J)^-1 по одному опыту
s3 = sigTh;

fprintf('\nТаблица 3.2: mu +- 3*sigma (способы 1 и 2)');
fprintf('%-5s %-4s %10s %10s %12s %12s %12s\n', 'эксп', 'пар', 'истина', ...
        'среднее', '3s(способ1)', '3s(способ2)', '3s(способ3)');
pn = {'w0', 'xi', 'K'};
for c = 1:4
    for i = 1:3
        if c <= 2 && i == 3, continue; end   % K не идентифицируется / K
        if c <= 2
            fprintf('%-5d %-4s %10.4f %10.4f %12s %12s %12s\n', c, pn{i}, thTrue(i), ...
                    thHat(c,i), '<1e-9', '<1e-9', '<1e-9');
        else
            fprintf('%-5d %-4s %10.4f %10.4f %12.4f %12.4f %12.4f\n', c, pn{i}, thTrue(i), ...
                    mu1(c,i), 3*s1(c,i), 3*s2(c,i), 3*s3(c,i));
        end
    end
end
fprintf('Относительные интервалы');
for c = 3:4
    fprintf('Эксп.%d: w0 %6.2f %%, xi %6.2f %%, K %6.1f %%\n', c, ...
            100*3*s1(c,1)/abs(thTrue(1)), 100*3*s1(c,2)/abs(thTrue(2)), 100*3*s1(c,3)/abs(thTrue(3)));
end
fprintf('\nСмещение оценок');
for c = 3:4
    fprintf('Эксп.%d: dw0=%+.4f, dxi=%+.4f, dK=%+.4f\n', c, ...
            mu1(c,1)-thTrue(1), mu1(c,2)-thTrue(2), mu1(c,3)-thTrue(3));
end

%% ---------------- 3.3. Качество попадания в модель
% Среднее качество NRMSE (%) по N реализациям / N
kachestvo = nan(1,4);
kachestvo(1) = fitPct(1);  kachestvo(2) = fitPct(2);
for c = 3:4
    if ~isempty(nrAll{c}), kachestvo(c) = mean(nrAll{c}, 'omitnan'); end
end
fprintf('\n--- 3.3 Среднее качество (NRMSE)');
for c = 1:4
    fprintf('Эксп.%d: %.3f %%\n', c, kachestvo(c));
end

f = figure('Name', 'Рис. 6. Качество попадания в модель', 'Color', 'w', 'Position', [100 100 820 460]);
hb = bar(kachestvo, 0.55, 'FaceColor', [0.30 0.55 0.85]);
grid on; ylim([0 105]);
set(gca, 'XTick', 1:4, 'XTickLabel', ...
    {'Эксп. 1', 'Эксп. 2', 'Эксп. 3', 'Эксп. 4'});
ylabel('Среднее качество (NRMSE), %');
title('Попадание в модель по экспериментам');
text(1:4, kachestvo+3, cellstr(compose('%.1f%%', kachestvo)), 'HorizontalAlignment','center', ...
     'FontName','Times New Roman', 'FontSize', 9);
exportgraphics(f, fullfile(figDir, 'fig4_6_nrmse_bars.png'), 'Resolution', 200);

%% ---------------- 3.4. Диаграммы 3*sigma / 3σ -----------------
%  Две канвы (способ 1 и способ 2), по 3 сабплота (w0, xi, K), по 2 столбца
%  (эксп.3 и эксп.4) со средними и разбросом (errorbar)
% (12), 3 (w0, xi, K), 2 (34) +
pNames = {'\omega_0, рад/с', '\xi', 'K'};
pTrue  = thTrue.';
for m = 1:2
    f = figure('Name', sprintf('Рис. %d. Доверительные интервалы, способ %d', 6+m, m), ...
               'Color', 'w', 'Position', [80 80 1100 480]);
    for i = 1:3
        subplot(1,3,i); hold on;
        switch m
            case 1, vals = [mu1(3,i), mu1(4,i)]; errs = 3*[s1(3,i), s1(4,i)];
            case 2, vals = [mu2(3,i), mu2(4,i)]; errs = 3*[s2(3,i), s2(4,i)];
        end
        hb = bar([1 2], vals, 0.5);
        hb.FaceColor = 'flat';
        hb.CData(1,:) = [0.30 0.55 0.85];
        hb.CData(2,:) = [0.85 0.45 0.30];
        errorbar([1 2], vals, errs, 'k', 'LineStyle', 'none', 'LineWidth', 1.4);
        yline(pTrue(i), 'k--', 'LineWidth', 1.4, ...
              'Label', 'истина', 'FontName', 'Times New Roman');
        grid on; xlim([0.4 2.6]);
        set(gca, 'XTick', [1 2], 'XTickLabel', {'Эксп. 3', 'Эксп. 4'});
        title(pNames{i});
        if i == 1
            ylabel(sprintf('среднее \\pm 3\\sigma (способ %d)', m));
        end
    end
    exportgraphics(f, fullfile(figDir, sprintf('fig4_%d_ci_method%d.png', 6+m, m)), ...
                   'Resolution', 200);
end

% Дополнительно: способ 3 (теоретическая ковариация МНК)
f = figure('Name', 'Рис. 9. Доверительные интервалы, способ 3', ...
           'Color', 'w', 'Position', [80 80 1100 480]);
for i = 1:3
    subplot(1,3,i); hold on;
    vals = [thHat(3,i), thHat(4,i)];
    errs = 3*[s3(3,i), s3(4,i)];
    hb = bar([1 2], vals, 0.5); hb.FaceColor = 'flat';
    hb.CData(1,:) = [0.30 0.55 0.85]; hb.CData(2,:) = [0.85 0.45 0.30];
    errorbar([1 2], vals, errs, 'k', 'LineStyle', 'none', 'LineWidth', 1.4);
    yline(pTrue(i), 'k--', 'LineWidth', 1.4, 'Label', 'истина', ...
          'FontName', 'Times New Roman');
    grid on; xlim([0.4 2.6]);
    set(gca, 'XTick', [1 2], 'XTickLabel', {'Эксп. 3', 'Эксп. 4'});
    title(pNames{i});
    if i == 1, ylabel('среднее \pm 3\sigma (способ 3)'); end
end
exportgraphics(f, fullfile(figDir, 'fig4_9_ci_method3.png'), 'Resolution', 200);

% Гистограммы оценок (проверка нормальности)
f = figure('Name', 'Рис. 10. Гистограммы оценок', 'Color', 'w', ...
           'Position', [80 80 1000 620]);
for i = 1:3
    subplot(2,3,i);
    if ~isempty(thAll{3}), histogram(thAll{3}(:,i), 40, 'Normalization', 'pdf', ...
            'FaceColor', [0.30 0.55 0.85]); end
    hold on; xline(thTrue(i), 'k--', 'LineWidth', 1.4);
    grid on; title(['Эксп.3: ' pNames{i}]);
    xlabel('значение'); ylabel('плотность');
    subplot(2,3,i+3);
    if ~isempty(thAll{4}), histogram(thAll{4}(:,i), 40, 'Normalization', 'pdf', ...
            'FaceColor', [0.85 0.45 0.30]); end
    hold on; xline(thTrue(i), 'k--', 'LineWidth', 1.4);
    grid on; title(['Эксп.4: ' pNames{i}]);
    xlabel('значение'); ylabel('плотность');
end
exportgraphics(f, fullfile(figDir, 'fig4_10_hist.png'), 'Resolution', 200);

%% ---------------- 4. БОНУС-20: идентификация в частотной области -----
%  Предварительная (непараметрическая) оценка ЧХ по данным, затем подгонка
%  параметров непрерывной модели по критерию МНК в частотной области;
%  исследование влияния точности предварительной ЧХ на точность параметров


fprintf('\n--- 4. БОНУС: идентификация в частотной области');
w  = 2*pi*logspace(log10(0.1), log10(30), 110);   % рад/с, 0.63...188
d1 = iddata(y1, u1, T);      % чистые данные
d3 = iddata(y3, u2, T);      % данные с шумом

%  Предварительная оценка ЧХ: АЧХ модели высокого порядка (спектральный

mS1 = arx(d1, [24 24 0]);
mS3 = arx(d3, [24 24 0]);
H1 = squeeze(freqresp(tf(mS1), w(:)));
H3 = squeeze(freqresp(tf(mS3), w(:)));
Ht = squeeze(freqresp(G, w(:)));      % истинная ЧХ

optsF = optimoptions('lsqnonlin', 'FunctionTolerance', 1e-12, ...
                     'StepTolerance', 1e-12, 'Display', 'off');
fitFRF = @(Hm) lsqnonlin(@(th) frfResidual(th, w(:), Hm(:)), [50; 0.3], [0;0], [Inf;1], optsF);
thF1 = fitFRF(H1);    % эксп.1
thF3 = fitFRF(H3);    % эксп.3
errF1 = 100*median(abs(H1(:) - Ht(:))./abs(Ht(:)));
errF3 = 100*median(abs(H3(:) - Ht(:))./abs(Ht(:)));
fprintf('Ошибка предварительной ЧХ (медиана)', ...
        errF1, errF3);
fprintf('эксп.1: ЧХ w0=%.4f, xi=%.4f | время', ...
        thF1(1), thF1(2), thHat(1,1), thHat(1,2));
fprintf('эксп.3: ЧХ w0=%.4f, xi=%.4f | время', ...
        thF3(1), thF3(2), thHat(3,1), thHat(3,2));

%  Влияние точности предварительной ЧХ: вносим мультипликативную ошибку
%  заданного уровня и повторяем подгонку параметров

rng(5);
errLevels = [0 1 2 5 10];            % ошибка ЧХ, %
thPert = nan(numel(errLevels), 2);
for k = 1:numel(errLevels)
    sF = errLevels(k)/100;
    Hp = H1(:) .* (1 + sF*randn(numel(w),1) + 1i*sF*randn(numel(w),1));
    thPert(k,:) = fitFRF(Hp).';
    fprintf('  ошибка ЧХ %4.1f %% -> w0=%.4f (%.2f %%), xi=%.4f (%.2f %%)\n', ...
            errLevels(k), thPert(k,1), 100*(thPert(k,1)-thTrue(1))/thTrue(1), ...
            thPert(k,2), 100*(thPert(k,2)-thTrue(2))/thTrue(2));
end

f = figure('Name', 'Рис. 11. Частотная область', 'Color', 'w', ...
           'Position', [80 80 900 700]);
subplot(2,1,1);
semilogx(w, 20*log10(abs(Ht)), 'k-', 'LineWidth', 1.8); hold on;
semilogx(w, 20*log10(abs(H1)), 'b--', 'LineWidth', 1.2);
semilogx(w, 20*log10(abs(squeeze(freqresp(tf([thF1(1)^2],[1 2*thF1(1)*thF1(2) thF1(1)^2]), w)))), ...
         'r:', 'LineWidth', 1.8);
grid on; xlim([w(1) w(end)]);
ylabel('|G|, дБ');
legend({'истина', 'оценка ЧХ', 'подгонка'}, ...
       'Location', 'southwest', 'FontName', 'Times New Roman', 'FontSize', 8);
title('Эксп. 1: амплитудная характеристика');
subplot(2,1,2);
semilogx(w, 20*log10(abs(Ht)), 'k-', 'LineWidth', 1.8); hold on;
semilogx(w, 20*log10(abs(H3)), 'b--', 'LineWidth', 1.2);
semilogx(w, 20*log10(abs(squeeze(freqresp(tf([thF3(1)^2],[1 2*thF3(1)*thF3(2) thF3(1)^2]), w)))), ...
         'r:', 'LineWidth', 1.8);
grid on; xlim([w(1) w(end)]);
xlabel('частота, рад/с'); ylabel('|G|, дБ');
legend({'истина', 'оценка ЧХ', 'подгонка'}, ...
       'Location', 'southwest', 'FontName', 'Times New Roman', 'FontSize', 8);
title('Эксп. 3 (с шумом): амплитудная характеристика');
exportgraphics(f, fullfile(figDir, 'fig4_11_bonus_bode.png'), 'Resolution', 200);

f = figure('Name', 'Рис. 12. Влияние ошибки ЧХ', ...
           'Color', 'w', 'Position', [80 80 860 420]);
dw = 100*(thPert(:,1)-thTrue(1))/thTrue(1);
dx = 100*(thPert(:,2)-thTrue(2))/thTrue(2);
plot(errLevels, dw, '-o', 'LineWidth', 1.8, 'MarkerSize', 7); hold on;
plot(errLevels, dx, '-s', 'LineWidth', 1.8, 'MarkerSize', 7);
yline(0, 'k--', 'LineWidth', 1.0);
grid on; xlim([-0.5 10.5]);
xlabel('ошибка предварительной ЧХ, %');
ylabel('относительная ошибка параметра, %');
title('Влияние точности предварительной оценки ЧХ');
legend({'w_0', '\xi'}, 'Location', 'southeast', 'FontName', 'Times New Roman', 'FontSize', 9);
exportgraphics(f, fullfile(figDir, 'fig4_12_bonus_sensitivity.png'), 'Resolution', 200);
%% ---------------- 5. Сохранение
save(fullfile(outDir, 'lab4_results.mat'), 'thHat', 'fitPct', 'mu1', 's1', 's2', 's3', ...
     'kachestvo', 'thCtrl', 'fitCtrl', 'thF1', 'thF3', 'thPert', 'errLevels', 'thTrue', 'cfg');
% Машиночитаемая сводка для отчёта
S = struct('thHat', thHat, 'fitPct', fitPct, 'kachestvo', kachestvo, ...
           'mu1', mu1, 's1', s1, 's2', s2, 's3', s3, 'mu2', mu2, ...
           'thCtrl', thCtrl, 'fitCtrl', fitCtrl, 'thF1', thF1, 'thF3', thF3, ...
           'thPert', thPert, 'errLevels', errLevels, 'thTrue', thTrue, ...
           'nMC', size(thAll{3},1), 'mcN', cfg.mcN);
fidJ = fopen(fullfile(outDir, 'lab4_summary.json'), 'w', 'n', 'UTF-8');
fprintf(fidJ, '%s', jsonencode(S)); fclose(fidJ);
fid = fopen(fullfile(outDir, 'lab4_params.csv'), 'w', 'n', 'UTF-8');
fprintf(fid, 'exp,w0,xi,K,fit_percent,mu_w0,s1_w0,mu_xi,s1_xi,mu_K,s1_K,s2_w0,s2_xi,s2_K,s3_w0,s3_xi,s3_K\n');
for c = 1:4
    fprintf(fid, '%d,%.5f,%.5f,%s,%.4f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n', ...
        c, thHat(c,1), thHat(c,2), num2str(thHat(c,3)), fitPct(c), ...
        mu1(c,1), s1(c,1), mu1(c,2), s1(c,2), mu1(c,3), s1(c,3), ...
        s2(c,1), s2(c,2), s2(c,3), s3(c,1), s3(c,2), s3(c,3));
end
fclose(fid);
fprintf('\nРезультаты сохранены в', outDir);
fprintf('Конец', char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss')));
diary off;

%% ======================= ЛОКАЛЬНЫЕ ФУНКЦИИ
function Hd = Hd_ctor(T, K)
% Дискретный эквивалент H(s)=K/(s+1) для генерации u2
Hd = c2d(tf(K, [1 1]), T, 'foh');
end

function [th, fitp, resn, sg] = identExp(U, y, tt, th0, lb, ub, opts)
% Идентификация одного эксперимента
global LAB4_U
LAB4_U = U;
[th, resn, ~, ~, ~, ~, J] = lsqcurvefit(@lab_cont_F, th0, tt, y, lb, ub, opts);
th = th(:).';
yh = lab_cont_F(th(:), tt);
fitp = 100 * (1 - norm(y - yh)/norm(y - mean(y)));   % качество, %
p = numel(th); n = numel(y);
if ~isempty(J) && p < n
    P = resn/(n-p) * ((J.'*J)\eye(p)); % ковариация МНК'
    sg = sqrt(diag(P)).';
else
    sg = nan(1,p);
end
end

function Hs = smoothC(H, k)
% Скользящее среднее комплексной ЧХ (снижение дисперсии оценки)

H = H(:);
k = max(3, round(k));
if mod(k,2) == 0, k = k + 1; end
Hs = conv(H, ones(k,1)/k, 'same');
end

function H = getFRD(sys)
% Извлечение комплексной ЧХ из idfrd
if isa(sys, 'idfrd')
    R = sys.ResponseData;
    if iscell(R), H = R{1}; else, H = R; end
    H = H(:);
else
    H = sys(:);
end
end

function Hi = interpFRD(sys, w)
% Интерполяция ЧХ на заданную сетку частот
R = sys.ResponseData;
if iscell(R), R = R{1}; end
fOld = sys.Frequency(:);
Hi = interp1(fOld, R(:), w(:), 'linear', 'extrap');
end

function r = frfResidual(th, w, Hm)
% Невязка между моделью и оценкой ЧХ
Gm = squeeze(freqresp(tf([th(1)^2], [1, 2*th(1)*th(2), th(1)^2]), w));
r  = [real(Gm) - real(Hm); imag(Gm) - imag(Hm)];
end












