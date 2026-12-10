function lab_cont_mc(caseId, idxFrom, idxTo, seedBase, dataFile, outFile)
%LAB_CONT_MC  Один блок метода Монте-Карло для лабораторной работы №4
%
%  Входные параметры:
%    caseId   — номер эксперимента (3 или 4);
%    idxFrom  — первый номер повторения;
%    idxTo    — последний номер повторения;
%    seedBase — базовое зерно генератора случайных чисел;
%    dataFile — файл с данными эксперимента;
%    outFile  — файл результата.
%
%  Идея: в каждой итерации генерируется НОВАЯ реализация измерительного шума
%  n = 0.1*u1, которая подаётся на второй вход модели W(s), а данные (y3, y4)
%  остаются прежними. Результаты сохраняются каждые 500 итераций.
% -------------------------------------------------------------------------
global LAB4_U LAB4_K0

S = load(dataFile); % загрузка данных
t  = S.t;  T = S.T;  tt = t;
K0 = S.Kf;
LAB4_K0 = K0;

if caseId == 3
 uIn = S.u2; y = S.y3; % эксперимент 3
else
 uIn = S.u1; y = S.y4; % эксперимент 4
end
N = numel(t);

% Начальное приближение и границы
th0 = S.th0_3;   lb = S.lb3;   ub = S.ub3;
opts = S.opts;

nRep = idxTo - idxFrom + 1;
theta  = nan(nRep, 3);
nrmse  = nan(nRep, 1);

for k = 1:nRep
    idx = idxFrom + k - 1;
 rng(seedBase + idx); % независимые реализации
 nNoise = 0.1 * randn(N, 1); % новая реализация шума
 LAB4_U = [uIn, nNoise]; % 2-й вход модели
    try
        th = lsqcurvefit(@lab_cont_F, th0, tt, y, lb, ub, opts);
        yh = lab_cont_F(th, tt);
        theta(k,:) = th(:).';
 % качество попадания в модель (NRMSE, %)
        nrmse(k) = 100 * (1 - norm(y - yh)/norm(y - mean(y)));
    catch
 % пропуск неудачной итерации
    end
    % промежуточное сохранение (чтобы результаты не терялись)
 %,
    if mod(k, 500) == 0
        save(outFile, 'theta', 'nrmse', 'caseId', 'idxFrom', 'idxTo', 'seedBase');
        fprintf('  case %d: %d/%d\n', caseId, k, nRep);
    end
end

save(outFile, 'theta', 'nrmse', 'caseId', 'idxFrom', 'idxTo', 'seedBase');
fprintf('case %d: reps %d..%d готово', ...
        caseId, idxFrom, idxTo, 100*mean(~isnan(theta(:,1))));
end
