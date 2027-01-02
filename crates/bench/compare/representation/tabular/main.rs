//! Compare fixed supervised fits on public UCI data. No Python runtime is needed.
//! See protocol.md for dataset credits and fixed validation choices.
use arbolearn::{
    learning::{KMeans, Standardizer, evaluate, grouped_folds, linear::Linear, log_loss},
    rng::Rng,
    root::masked_argmax,
    utility::GeneralSum,
};
use std::{env, error::Error, fs, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Row<const N: usize, Y> = ([f64; N], Y);
const FOLDS: usize = 5;
const PENALTY: f64 = 1.;

struct Dataset<const N: usize, Y> {
    rows: Vec<Row<N, Y>>,
    order: Vec<usize>,
}

fn read_rows<const N: usize, Y>(
    path: &Path,
    count: usize,
    parse: fn(&str) -> Result<Row<N, Y>>,
) -> Result<Dataset<N, Y>> {
    let file = fs::read_to_string(path)?;
    let mut rows = file
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .enumerate()
        .map(|(id, line)| parse(line).map(|row| (id, row)))
        .collect::<Result<Vec<_>>>()?;
    if rows.len() != count {
        return Err("wrong number of rows".into());
    }
    Rng::new(317).shuffle(&mut rows);
    let (order, rows) = rows.into_iter().unzip();
    Ok(Dataset { rows, order })
}

// Reserve the last coordinate for the intercept. It is constant in the fit.
fn features<'a, const N: usize>(measurements: impl Iterator<Item = &'a str>) -> Result<[f64; N]> {
    let mut row = [0.; N];
    let (_, input) = row.split_last_mut().ok_or("missing intercept")?;
    let mut measurements = measurements;
    for x in input {
        *x = measurements.next().ok_or("missing field")?.parse::<f64>()?;
        if !x.is_finite() {
            return Err("invalid feature".into());
        }
    }
    if measurements.next().is_some() {
        return Err("extra field".into());
    }
    Ok(row)
}

fn iris(s: &str) -> Result<Row<5, usize>> {
    let (x, y) = s.rsplit_once(',').ok_or("missing species")?;
    let id = match y {
        "Iris-setosa" => 0,
        "Iris-versicolor" => 1,
        "Iris-virginica" => 2,
        _ => return Err("unknown species".into()),
    };
    Ok((features(x.split(','))?, id))
}

fn wine(s: &str) -> Result<Row<14, usize>> {
    let (y, x) = s.split_once(',').ok_or("missing cultivar")?;
    let id = match y {
        "1" => 0,
        "2" => 1,
        "3" => 2,
        _ => return Err("unknown cultivar".into()),
    };
    Ok((features(x.split(','))?, id))
}

fn airfoil(s: &str) -> Result<Row<6, f64>> {
    let mut fields = s.split_whitespace();
    let y: f64 = fields.next_back().ok_or("missing level")?.parse()?;
    if !y.is_finite() {
        return Err("invalid level".into());
    }
    Ok((features(fields)?, y))
}

struct Split<const N: usize, Y> {
    train: Vec<Row<N, Y>>,
    test: Vec<Row<N, Y>>,
}

fn partition<const N: usize, Y: Copy>(
    rows: &[Row<N, Y>],
    folds: &[usize],
    fold: usize,
) -> Result<Split<N, Y>> {
    if rows.len() != folds.len() {
        return Err("missing fold assignment".into());
    }
    let assigned = rows.iter().zip(folds);
    let scale = Standardizer::fit(
        assigned
            .clone()
            .filter_map(|((x, _), &f)| (f != fold).then_some(x)),
    )?;
    let mut train = Vec::new();
    let mut test = Vec::new();
    for (&(x, y), &f) in assigned {
        let dst = if f == fold { &mut test } else { &mut train };
        let mut x = scale.transform(x)?;
        *x.last_mut().ok_or("missing intercept")? = 1.;
        dst.push((x, y));
    }
    Ok(Split { train, test })
}

fn class(row: &[f64]) -> Result<usize> {
    Ok(masked_argmax(row, None, None)?.0)
}

fn classify<const N: usize>(data: Split<N, usize>, fold: usize) -> Result<[f64; 5]> {
    let model = Linear::<N, 3>::fit_classifier(data.train.iter().copied(), PENALTY)?;
    let x: Vec<_> = data.train.iter().map(|(row, _)| *row).collect();
    let groups = KMeans::fit(&x, 3, &mut Rng::new(318 + fold as u64))?;
    let mut totals = [0.; 3];
    let mut counts = [[0.; 3]; 3];
    for (x, y) in data.train {
        *totals.get_mut(y).ok_or("invalid label")? += 1.;
        let group = groups.predict(x)?.0;
        *counts
            .get_mut(group)
            .and_then(|row| row.get_mut(y))
            .ok_or("invalid vote")? += 1.;
    }
    let majority = class(&totals)?;
    let summary = evaluate(&model, data.test, |model, (x, y)| -> Result<_> {
        let labels = counts.get(groups.predict(x)?.0).ok_or("missing center")?;
        let vote = if *labels == [0.; 3] {
            majority
        } else {
            class(labels)?
        };
        let logits = model.predict(x);
        let brier = model
            .probabilities(x)?
            .iter()
            .enumerate()
            .map(|(i, p)| (p - f64::from(i == y)).powi(2))
            .sum();
        Ok(GeneralSum([
            f64::from(majority == y),
            f64::from(vote == y),
            f64::from(class(&logits)? == y),
            log_loss(&logits, y)?,
            brier,
        ]))
    })?;
    Ok(summary.value.0)
}

fn regress(data: Split<6, f64>, _: usize) -> Result<[f64; 4]> {
    let base = evaluate(&(), &data.train, |_, &(_, y)| -> Result<_> { Ok(y) })?.value;
    let model = Linear::fit(data.train.iter().map(|&(x, y)| (x, [y - base])), PENALTY)?;
    let summary = evaluate(&model, data.test, |model, (x, y)| -> Result<_> {
        let [offset] = model.predict(x);
        let (b, d) = (base - y, base + offset - y);
        Ok(GeneralSum([b * b, b.abs(), d * d, d.abs()]))
    })?;
    Ok(summary.value.0)
}

// Pool losses by row count, then take a square root for RMSE.
fn report<const N: usize, Y: Copy, const M: usize>(
    task: &str,
    policy: &str,
    dataset: &Dataset<N, Y>,
    print_folds: bool,
    folds: &[usize],
    metrics: [(&str, &str); M],
    fit: fn(Split<N, Y>, usize) -> Result<[f64; M]>,
) -> Result<()> {
    if print_folds {
        for (&row, &fold) in dataset.order.iter().zip(folds) {
            println!("{task},{policy},{row},{fold}");
        }
        return Ok(());
    }
    let rows = &dataset.rows;
    let print = |fold: &str, count, values: [f64; M]| {
        for ((model, metric), x) in metrics.into_iter().zip(values) {
            let value = if metric == "rmse" { x.sqrt() } else { x };
            println!("{task},{policy},{fold},{count},{model},{metric},{value:.12}");
        }
    };
    let mut total = [0.; M];
    for fold in 0..FOLDS {
        let data = partition(rows, folds, fold)?;
        let count = data.test.len();
        let mean = fit(data, fold)?;
        print(&fold.to_string(), count, mean);
        for (out, x) in total.iter_mut().zip(mean) {
            *out += x * count as f64 / rows.len() as f64;
        }
    }
    print("all", rows.len(), total);
    Ok(())
}

fn classification<const N: usize>(
    name: &str,
    dataset: &Dataset<N, usize>,
    print_folds: bool,
) -> Result<()> {
    let folds = grouped_folds(
        FOLDS,
        dataset.rows.iter().map(|(x, _)| [x.map(f64::to_bits)]),
    )?;
    report(
        name,
        "group",
        dataset,
        print_folds,
        &folds,
        [
            ("majority", "accuracy"),
            ("cluster", "accuracy"),
            ("logistic", "accuracy"),
            ("logistic", "log_loss"),
            ("logistic", "brier"),
        ],
        classify,
    )
}

fn condition([_, angle, chord, speed, thickness, _]: [f64; 6]) -> [u64; 4] {
    [angle, chord, speed, thickness].map(f64::to_bits)
}

fn main() -> Result<()> {
    let dir = env::args_os()
        .nth(1)
        .ok_or("expected the UCI data directory")?;
    let print_folds = match env::args_os().skip(2).collect::<Vec<_>>().as_slice() {
        [] => false,
        [flag] if flag == "--folds" => true,
        _ => return Err("usage: tabular DIR [--folds]".into()),
    };
    let path = Path::new(&dir);
    let flowers = read_rows(&path.join("bezdekIris.data"), 150, iris)?;
    let wines = read_rows(&path.join("wine.data"), 178, wine)?;
    let sound = read_rows(&path.join("airfoil_self_noise.dat"), 1503, airfoil)?;
    if print_folds {
        println!("task,partition,row,fold");
    } else {
        println!("task,partition,fold,rows,model,metric,value");
    }
    classification("iris", &flowers, print_folds)?;
    classification("wine", &wines, print_folds)?;
    let groups = grouped_folds(FOLDS, sound.rows.iter().map(|(x, _)| [condition(*x)]))?;
    let separate = grouped_folds(FOLDS, (0..sound.rows.len()).map(|i| [i]))?;
    for (policy, folds) in [("group", groups), ("row", separate)] {
        report(
            "airfoil",
            policy,
            &sound,
            print_folds,
            &folds,
            [
                ("mean", "rmse"),
                ("mean", "mae"),
                ("linear", "rmse"),
                ("linear", "mae"),
            ],
            regress,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_features_never_change_training_statistics() -> Result<()> {
        let rows = [([1., 0.], 2), ([3., 0.], 1), ([20., 0.], 0)];
        let data = partition(&rows, &[1, 2, 0], 0)?;
        assert_eq!(data.train, [([-1., 1.], 2), ([1., 1.], 1)]);
        assert_eq!(data.test, [([18., 1.], 0)]);
        Ok(())
    }

    #[test]
    fn conditions_exclude_both_frequency_and_noise_level() -> Result<()> {
        let (a, _) = airfoil("800 2 0.3048 71.3 0.00266 126.201")?;
        let (b, _) = airfoil("1000 2 0.3048 71.3 0.00266 125.201")?;
        assert_eq!(condition(a), condition(b));
        assert!(airfoil("1000 2 71.3 0.00266 125.201").is_err());
        assert!(iris("5.,3.1,1.4,NaN,Iris-setosa").is_err());
        Ok(())
    }
}
