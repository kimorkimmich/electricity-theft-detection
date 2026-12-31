package com.electricitytheft;

import java.io.*;
import java.nio.file.*;
import java.security.*;
import java.time.*;
import java.time.format.*;
import java.util.*;
import org.apache.commons.csv.*;
import com.fasterxml.jackson.databind.ObjectMapper;

public class R4 {
    static final LocalDate first = LocalDate.of(2014,1,1), gap = LocalDate.of(2016,9,18);
    static final int g = (int)(gap.toEpochDay()-first.toEpochDay());
    static final String[] names = XGBoostDataLoader.FEATURE_NAMES;
    static final Path root = Path.of("dataset","r4-v2").toAbsolutePath().normalize();
    static final DateTimeFormatter fmt = DateTimeFormatter.ofPattern("M/d/uuuu", Locale.US)
            .withResolverStyle(ResolverStyle.STRICT);
    static void check(boolean ok) { if (!ok) throw new IllegalStateException("R4 invariant failed"); }

    static class Grid {
        LocalDate[] days;
        int[] lag, breaks;
        Grid(boolean dense) {
            days = first.datesUntil(LocalDate.of(2016,11,1)).filter(d -> dense || !gap.equals(d))
                    .toArray(LocalDate[]::new);
            lag = new int[days.length];
            breaks = new int[days.length+1];
            for (int i=0;i<days.length;i++) {
                lag[i] = Math.max(-1,Arrays.binarySearch(days,days[i].minusDays(7)));
                breaks[i+1] = breaks[i]+(i>0 && !days[i-1].plusDays(1).equals(days[i]) ? 1 : 0);
            }
        }
        double[] features(double[] values) {
            check(values.length==days.length);
            return FeatureExtractor.calculateFeatures(values,days,lag,breaks);
        }
    }
    static final Grid full = new Grid(true), sparse = new Grid(false);
    static double[] omit(double[] a) {
        double[] b = Arrays.copyOf(a,1034);
        System.arraycopy(a,g+1,b,g,1034-g);
        return b;
    }
    static double[] cap(double[] a) {
        double sum=0, ss=0;
        for (double x:a) sum+=x;
        double mean=sum/a.length;
        for (double x:a) ss+=(x-mean)*(x-mean);
        double threshold=mean+2*Math.sqrt(ss/a.length);
        double[] b=a.clone();
        for(int j=0;j<b.length;j++) b[j]=Math.min(b[j],threshold);
        return b;
    }
    static void fill(double[] a) {
        int left=-1;
        for (int r=0;r<a.length;r++) if(Double.isFinite(a[r])) {
            if(left<0) Arrays.fill(a,0,r,a[r]);
            else for(int j=left+1;j<r;j++) a[j]=a[left]+(a[r]-a[left])*(j-left)/(r-left);
            left=r;
        }
        check(left>=0);
        Arrays.fill(a,left+1,a.length,a[left]);
    }
    static class Stats {
        long n;
        int consumers;
        double max, sum;
        double[] diffs=new double[256];
        void add(double d) {
            check(Double.isFinite(d));
            if(d==0) return;
            if(n==diffs.length) diffs=Arrays.copyOf(diffs,2*diffs.length);
            diffs[(int)n++]=d;
            sum+=d;
            max=Math.max(max,d);
        }
        String report() {
            Arrays.sort(diffs,0,(int)n);
            return n+","+consumers+","+(n==0?"NA":diffs[(int)((n-1)/2)])+","+(n==0?"NA":sum/n)+","+max;
        }
    }
    static Map<String,Stats> stats=new LinkedHashMap<>();
    static void compare(String key,double[] x,double[] y,boolean feature) {
        for (int precision=0;precision<=(feature?1:0);precision++) {
            String p=key+","+(precision==0?"double":"float");
            Stats total=stats.computeIfAbsent(p+",ALL",k->new Stats());
            long before=total.n;
            for(int j=0;j<x.length;j++) {
                double a=precision==0?x[j]:(float)x[j], b=precision==0?y[j]:(float)y[j];
                double d=Math.abs(a-b);
                total.add(d);
                if(feature) {
                    Stats s=stats.computeIfAbsent(p+","+names[j],k->new Stats());
                    s.add(d);
                    if(d>0) s.consumers++;
                }
            }
            if(total.n>before) total.consumers++;
        }
    }
    static class Input {
        CSVParser parser;
        Iterator<CSVRecord> rows;
        List<String> header;
        int[] col=new int[1034];
        Input(VerifiedInput v,boolean feature) throws Exception {
            parser=CSVFormat.DEFAULT.parse(v.reader());
            rows=parser.iterator();
            header=rows.next().toList();
            check(header.containsAll(List.of("CONS_NO","FLAG")) && header.size()==(feature?19:1036));
            if(feature) check(header.subList(2,19).equals(List.of(names)));
            else {
                Map<LocalDate,Integer> map=new TreeMap<>();
                for(int i=0;i<header.size();i++) if(!Set.of("CONS_NO","FLAG").contains(header.get(i)))
                    map.put(LocalDate.parse(header.get(i),fmt),i);
                check(map.keySet().equals(new TreeSet<>(List.of(sparse.days))));
                for(int i=0;i<1034;i++) col[i]=map.get(sparse.days[i]);
            }
        }
        CSVRecord next(String id,int y) {
            var row=rows.next();
            check(row.size()==header.size() && row.get(header.indexOf("CONS_NO")).trim().equals(id)
                    && row.get(header.indexOf("FLAG")).trim().equals(""+y));
            return row;
        }
        double[] read(String id,int y,boolean feature) {
            var r=next(id,y);
            double[] a=new double[feature?17:1034];
            for(int i=0;i<a.length;i++) a[i]=Double.parseDouble(r.get(feature?i+2:col[i]));
            return a;
        }
    }
    static Map<String,String> hashes=new TreeMap<>();
    static class Output {
        String name;
        MessageDigest digest=DevelopmentDataAccess.sha256();
        CSVPrinter writer;
        Output(String file,List<String> header) throws Exception {
            name=file;
            var stream=Files.newOutputStream(root.resolve(name),StandardOpenOption.CREATE_NEW);
            writer=new CSVPrinter(new BufferedWriter(new OutputStreamWriter(
                    new DigestOutputStream(stream,digest),java.nio.charset.StandardCharsets.UTF_8)),CSVFormat.DEFAULT);
            writer.printRecord(header);
        }
        void write(String id,int y,double[] values) throws Exception {
            writer.print(id);
            writer.print(y);
            for(double x:values) writer.print(x);
            writer.println();
        }
        void finish() throws Exception {
            writer.close();
            hashes.put(name,HexFormat.of().formatHex(digest.digest()));
        }
    }
    public static void main(String[] args) throws Exception {
        var access=DevelopmentDataAccess.open();
        var info=access.experimentInputs();
        check(info.get("variant").equals("CAPPED") && FeatureExtractor.CALCULATION_VERSION==2);
        var raw=new Input(access.input("sgcc_development_raw.csv"),false);
        var unc=new Input(access.input("sgcc_development_uncapped.csv"),false);
        var cap=new Input(access.input("sgcc_development_capped.csv"),false);
        var old=new Input(access.features(),true);
        check(full.days.length==1035 && sparse.days.length==1034 && names.length==17);
        System.out.println("Authenticated snapshots, calendar and schema OK");
        var days=new ArrayList<>(List.of("CONS_NO","FLAG"));
        for(var d:full.days) days.add(fmt.format(d));
        DevelopmentDataAccess.checkDirectory(root.getParent());
        Files.createDirectory(root);
        DevelopmentDataAccess.checkDirectory(root);
        Output c=new Output("capped.csv",days), u=new Output("uncapped.csv",days),
            cf=new Output(PreprocessingVariant.CAPPED.featureName(),old.header),
            uf=new Output(PreprocessingVariant.UNCAPPED.featureName(),old.header),
            mask=new Output("observation_mask.csv",List.of("CONS_NO","MASK"));
        Set<String> seen=new HashSet<>();
        int[][] counts=new int[5][2];
        int observed=0, zero=0, missing=0, invalid=0, edge=0, spans=0, cells=0, equal=0, offSpan=0;
        while(raw.rows.hasNext()) {
            var r=raw.rows.next();
            String id=r.get(raw.header.indexOf("CONS_NO")).trim();
            var assignment=access.assignments().get(id);
            int y=assignment.label();
            check(seen.add(id) && r.size()==1036 && r.get(raw.header.indexOf("FLAG")).trim().equals(""+y));
            counts[assignment.fold()][y]++;
            double[] a=new double[1035];
            char[] flags=new char[1035];
            for(int j=0;j<a.length;j++) {
                a[j]=Double.NaN;
                if(j==g) { flags[j]='G'; continue; }
                String s=r.get(raw.col[j<g?j:j-1]).trim();
                if(s.isBlank()||s.equalsIgnoreCase("nan")||s.equalsIgnoreCase("null")) {
                    flags[j]='M'; missing++; continue;
                }
                try { a[j]=Double.parseDouble(s); } catch(NumberFormatException ignored) {}
                if(!Double.isFinite(a[j])||a[j]<0) {
                    a[j]=Double.NaN; flags[j]='I'; invalid++;
                } else { flags[j]='O'; observed++; if(a[j]==0) zero++; }
            }
            int l=g-1,h=g+1;
            while(l>=0 && flags[l]!='O') l--;
            while(h<a.length && flags[h]!='O') h++;
            if(l<0||h==a.length) edge++;
            else if(h-l>2) {
                if(a[l]!=a[h]) { spans++; cells+=h-l-2; }
                else equal++;
            }
            fill(a);
            double[] b=cap(a), ao=omit(a), bo=omit(b), interim=cap(ao);
            double[] priorU=unc.read(id,y,false), priorC=cap.read(id,y,false), v1=old.read(id,y,true);
            for(int j=0;j<1034;j++) if(priorU[j]!=ao[j] && (j<=l || j>=h-1)) offSpan++;
            compare("U-common",priorU,ao,false);
            compare("C-common",priorC,bo,false);
            compare("C-interpolation",priorC,interim,false);
            compare("C-extra-day",interim,bo,false);
            compare("U-C",a,b,false);
            double[] math=sparse.features(priorC), repair=sparse.features(interim),
                    cv=full.features(b), uv=full.features(a);
            compare("v1-C",v1,cv,true);
            compare("v1-U",v1,uv,true);
            compare("math",v1,math,true);
            compare("interpolation",math,repair,true);
            compare("extra-day",repair,cv,true);
            compare("variant",uv,cv,true);
            c.write(id,y,b);
            u.write(id,y,a);
            cf.write(id,y,cv);
            uf.write(id,y,uv);
            mask.writer.printRecord(id,new String(flags));
            if(seen.size()%6000==0) System.out.println("Generated "+seen.size());
        }
        for(var input:List.of(raw,unc,cap,old)) {
            check(!input.rows.hasNext());
            input.parser.close();
        }
        check(seen.equals(access.assignments().keySet()) && seen.size()==36012);
        for(var output:List.of(c,u,cf,uf,mask)) output.finish();
        StringBuilder report=new StringBuilder("comparison,representation,feature,changed,consumers,lowerMedianAbsChanged,meanAbsChanged,maxAbs\n");
        stats.forEach((k,s)->report.append(k+","+s.report()+"\n"));
        Files.writeString(root.resolve("impact.csv"),report,StandardOpenOption.CREATE_NEW);
        System.out.printf("O=%d zero=%d M=%d I=%d gapEdge=%d unequal=%d cells=%d equal=%d outside=%d%n",
                observed,zero,missing,invalid,edge,spans,cells,equal,offSpan);
        System.out.println(Arrays.deepToString(counts));
        check(access.experimentInputs().equals(info));
        var doc=new TreeMap<String,Object>();
        doc.put("parent",info);
        doc.put("status","CANDIDATE_ONLY");
        doc.put("partition","development");
        doc.put("version",2);
        doc.put("historicalProvenance","UNVERIFIED");
        doc.put("foldCount",5);
        doc.put("foldCountsNegativePositive",counts);
        doc.put("expectedConsumers",seen.size());
        doc.put("featureCount",17);
        doc.put("featureNames",names);
        doc.put("featureCalculationVersion",FeatureExtractor.CALCULATION_VERSION);
        doc.put("calendar","2014-01-01 through 2016-10-31 inclusive, 1035 daily positions");
        doc.put("mask","O observed, M missing, I invalid, G absent 2016-09-18");
        doc.put("cleaning","linear by calendar day, nearest edges, CAPPED ceiling mean + 2 population SD");
        doc.put("assignments","unchanged parent assignments by CONS_NO");
        doc.put("sha256",hashes);
        for(var entry:hashes.entrySet()) {
            var file=root.resolve(entry.getKey());
            try(var reader=VerifiedInput.capture(file,entry.getValue()).reader()) {
                check(reader.lines().count()==36013);
            }
        }
        Files.writeString(root.resolve("proposed_manifest.json"),
                new ObjectMapper().writerWithDefaultPrettyPrinter().writeValueAsString(doc),StandardOpenOption.CREATE_NEW);
        System.out.println("Candidate digests verified");
    }
}
