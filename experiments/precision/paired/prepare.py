from pathlib import Path
s=Path('original.cpp').read_text()
def edit(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
edit('uint64_t seed = 42;', 'uint64_t seed = 42;\n    uint64_t init_seed = 1042;')
edit('rng(cfg.seed + 1000)', 'rng(cfg.init_seed)')
edit('else if (std::strcmp(argv[i], "--gradcheck")', '''else if (std::strcmp(argv[i], "--init-seed") == 0 && i + 1 < argc) cfg.init_seed = std::strtoull(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--gradcheck")''')
edit('    std::printf("Smooth (SiLU)', '''    if (!csv_path.empty()) {
        auto save = [&](const std::string &suffix,const auto &v){
            std::ofstream f(csv_path+suffix,std::ios::binary);
            f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(v[0]));
            if(!f) std::abort();
        };
        save(".init",init_w);
        save(".train",ds.tr_tok);
        save(".val",ds.va_tok);
    }
    std::printf("Smooth (SiLU)''')
edit('    double elapsed_s = 0.0;', '''    double elapsed_s = 0.0;
    double curvature = 0.0;
    int wolfe = -1;''')
edit('auto log_step = [&](int step, double alpha_used)', 'auto log_step = [&](int step, double alpha_used, double curvature=0, int wolfe=-1)')
edit('rec.alpha = alpha_used;', 'rec.alpha = alpha_used; rec.curvature=curvature; rec.wolfe=wolfe;')
edit('T yy = vec_dot(y_vec, y_vec);','''T yy = vec_dot(y_vec, y_vec);
            T ss = vec_dot(s_vec, s_vec);
            double curvature = ss > 0 ? to_f64(sy)/to_f64(ss) : 0;
            int wolfe = cur.obj <= f0 + c1 * best_a * dg0 && m_abs(vec_dot(g_cur,p)) <= -c2*dg0;''')
edit('log_step(step, to_f64(best_a));','log_step(step, to_f64(best_a),curvature,wolfe);')
edit('std::ofstream csv(csv_path);','std::ofstream csv(csv_path); csv.precision(17);')
edit('dir_resets,elapsed_s','dir_resets,elapsed_s,secant_curvature,strong_wolfe')
edit('<< r.elapsed_s <<','<< r.elapsed_s << "," << r.curvature << "," << r.wolfe <<')
Path('paired.cpp').write_text(s)
