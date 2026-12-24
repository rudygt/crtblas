from pathlib import Path
s=Path('fp128_lbfgs.cpp').read_text()
s=s.replace('T total_loss = T(0);','std::conditional_t<std::is_same_v<T,float>,double,T> total_loss = 0;').replace('return {total_loss * invB,','return {T(total_loss * invB),')
s=s.replace('T w2 = T(0);','std::conditional_t<std::is_same_v<T,float>,double,T> w2 = 0;').replace('w2 += params[i] * params[i];','w2 += T(params[i] * params[i]);').replace('m_sqrt(w2)','m_sqrt(T(w2))').replace('T(0.5) * lam * w2','T(0.5) * lam * T(w2)')
s=s.replace('if (!cfg.only_f64 && !cfg.skip_f128)', 'if (false)').replace('        SmoothGrokModel<double> m64','        if(false) { SmoothGrokModel<double> m64').replace('h64 = m64.train_lbfgs(ds, "FP64 ");','h64 = m64.train_lbfgs(ds, "FP64 "); }').replace('std::ofstream csv(csv_path);','std::ofstream csv(csv_path); csv.precision(17);')
Path('lbfgs_control.cpp').write_text(s)
