package com.electricitytheft;

import java.util.*;
import java.io.*;
import java.nio.file.*;
import java.time.*;
import java.time.format.*;
import org.apache.commons.csv.*;
import com.fasterxml.jackson.databind.*;

public class R4Check {
    static final LocalDate first=LocalDate.of(2014,1,1);
    static final int N=1035;
    static final DateTimeFormatter fmt=DateTimeFormatter.ofPattern("M/d/uuuu",Locale.US);
    static final String[] names=XGBoostDataLoader.FEATURE_NAMES;
    static final Path dir=Path.of("dataset/r4-v2").toAbsolutePath().normalize();
    static final double[] errors=new double[17];
    static long checks, variant, affectedVariant;
    static long[] fd=new long[17], dd=new long[17];
    static long imputedZero, clippedObserved, gapZero;
    static void require(boolean ok) { if(!ok) throw new IllegalArgumentException("Verification failed"); }
    static CSVParser parse(VerifiedInput input) throws Exception {
        return CSVFormat.DEFAULT.builder().setHeader().setSkipHeaderRecord(true).get().parse(input.reader());
    }
    static CSVParser read(JsonNode doc,String name) throws Exception {
        return parse(VerifiedInput.capture(dir.resolve(name),doc.path("sha256").path(name).asText()));
    }
    static double avg(double[] x) {return Arrays.stream(x).average().orElseThrow();}
    static double q(double[] s,int tenth) {
        int pos=(N-1)*tenth;
        return s[pos/10]+(s[pos/10+1]-s[pos/10])*(pos%10)/10;
    }
    static double[] reference(double[] x) {
        double[] s=x.clone();
        Arrays.sort(s);
        double min=s[0],max=s[N-1],median=s[N/2],mean=avg(x);
        double var=0,cube=0,trend=0,sat=0,weekday=0;
        int weekends=0,z=0,streak=0,best=0;
        double[] months=new double[34];
        for(int i=0;i<N;i++) {
            LocalDate d=first.plusDays(i);
            double delta=(x[i]-min)- (mean-min);
            var+=delta*delta;
            cube+=delta*delta*delta;
            trend+=(i-517)*delta;
            if(d.getDayOfWeek().getValue()>5) { sat+=x[i]; weekends++; }
            else weekday+=x[i];
            months[(d.getYear()-2014)*12+d.getMonthValue()-1]+=x[i]/d.lengthOfMonth();
            if(x[i]==0) z++;
            streak=x[i]<median/2?streak+1:0;
            best=Math.max(best,streak);
        }
        double sd=Math.sqrt(var/N),mm=avg(months),mv=0,drop=0;
        for(double m:months) mv+=(m-mm)*(m-mm);
        double xx=0,yy=0,xy=0;
        double mx=avg(Arrays.copyOfRange(x,7,N)),my=avg(Arrays.copyOf(x,N-7));
        boolean sameX=true,sameY=true;
        for(int i=7;i<N;i++) {
            double dx=x[i]-mx,dy=x[i-7]-my;
            xx+=dx*dx; yy+=dy*dy; xy+=dx*dy;
            sameX&=x[i]==x[7]; sameY&=x[i-7]==x[0];
        }
        for(int i=0;i<=N-60;i++) {
            double p=0,r=0;
            for(int j=29;j>=0;j--) {p+=x[i+j]; r+=x[i+30+j];}
            if(p>0) drop=Math.max(drop,1-r/p);
        }
        if(min==max) sd=0;
        return new double[]{mean,sd,min,max,median,mean==0?0:sd/mean,mean==0?0:max/mean,
                sd==0?0:cube/N/Math.pow(sd,3),q(s,1),q(s,9),z/(double)N,
                trend*12/(N*(N*N-1.0)),sameX||sameY?0:xy/Math.sqrt(xx*yy),
                weekday==0?0:sat*(N-weekends)/weekends/weekday,
                mm==0||min==max?0:Math.sqrt(mv/months.length)/mm,drop,best};
    }
    static void verify(double[] x,CSVRecord row) {
        double[] expected=reference(x);
        for(int j=0;j<17;j++) {
            double actual=Double.parseDouble(row.get(j+2));
            double error=Math.abs(actual-expected[j])/Math.max(1,Math.abs(expected[j]));
            errors[j]=Math.max(errors[j],error);
            checks++;
        }
    }
    public static void main(String[] args) throws Exception {
        require(args.length==1 && args[0].equals("f5bf4c09150f7db096b2f1d813876ab4aec45a1bf3ace2eb3ce92dc38217a06d"));
        var access=DevelopmentDataAccess.open();
        var doc=new ObjectMapper().readTree(VerifiedInput.capture(dir.resolve("proposed_manifest.json"),args[0]).reader());
        require(doc.path("parent").path("manifestSha256").asText().equals(DevelopmentDataAccess.PHASE_1C_PIN));
        var raw=parse(access.input("sgcc_development_raw.csv"));
        var old=parse(access.features());
        var c=read(doc,"capped.csv");
        var u=read(doc,"uncapped.csv");
        var fc=read(doc,PreprocessingVariant.CAPPED.featureName());
        var fu=read(doc,PreprocessingVariant.UNCAPPED.featureName());
        var mask=read(doc,"observation_mask.csv");
        var list=List.of(c,u,fc,fu,mask,old);
        var seen=new HashSet<String>();
        for(var csv:List.of(fc,fu)) require(csv.getHeaderNames().equals(old.getHeaderNames())
                && csv.getHeaderNames().subList(2,19).equals(List.of(names)));
        for(int i=0;i<N;i++) for(var csv:List.of(c,u))
            require(csv.getHeaderNames().get(i+2).equals(fmt.format(first.plusDays(i))));
        var columns=new HashMap<LocalDate,Integer>();
        raw.getHeaderMap().forEach((key,index)->{if(!Set.of("FLAG","CONS_NO").contains(key)) columns.put(LocalDate.parse(key,fmt),index);});
        int rows=0, missing=0, overHalf=0, over90=0;
        double largest=0, original=0, capped=0;
        char origin='?';
        int[] limits={100,1000,10000,100000};
        int[] events=new int[4], people=new int[4], measured=new int[4];
        for(var row:raw) {
            String id=row.get("CONS_NO");
            require(seen.add(id));
            var as=access.assignments().get(id);
            CSVRecord[] records=new CSVRecord[6];
            for(int k=0;k<6;k++) {
                var rec=list.get(k).iterator().next();
                require(rec.isConsistent() && rec.get(0).equals(id) && (k==4||rec.get(1).equals(""+as.label())));
                records[k]=rec;
            }
            String flags=records[4].get(1);
            require(flags.length()==N);
            double[] a=new double[N],b=new double[N];
            boolean clipped=false;
            int gaps=0;
            double peak=0;
            int prev=-1;
            for(int i=0;i<N;i++) {
                a[i]=Double.parseDouble(records[1].get(i+2));
                b[i]=Double.parseDouble(records[0].get(i+2));
                require(a[i]>=0 && b[i]>=0 && Double.isFinite(a[i]) && b[i]<=a[i]);
                var d=first.plusDays(i);
                char flag=flags.charAt(i);
                if(d.equals(LocalDate.of(2016,9,18))) {require(flag=='G'); if(a[i]==0) gapZero++;}
                else {
                    String cell=row.get(columns.get(d)).trim();
                    double value;
                    try { value=Double.parseDouble(cell); } catch(NumberFormatException ex) {value=Double.NaN;}
                    if(Double.isFinite(value)&&value>=0) require(flag=='O' && value==a[i]);
                    else require(flag==(cell.isEmpty()||"nan".equalsIgnoreCase(cell)||"null".equalsIgnoreCase(cell)?'M':'I'));
                }
                if(flag!='O' && flag!='G') gaps++;
                double delta=a[i]-b[i];
                peak=Math.max(peak,delta);
                if(delta>largest) {
                    largest=delta;
                    original=a[i];
                    capped=b[i];
                    origin=flag;
                }
                for(int k=0;k<limits.length;k++) if(delta>=limits[k]) {
                    events[k]++;
                    if(flag=='O') measured[k]++;
                }
                if(a[i]!=b[i]) {variant++; clipped=true; if(flag=='O') clippedObserved++;}
                if(flag=='O') {
                    for(int j=prev+1;j<i;j++) {
                        double expected=prev<0?a[i]:(a[prev]*(i-j)+a[i]*(j-prev))/(i-prev);
                        require(Math.abs(expected-a[j])<1e-10*Math.max(1,Math.abs(a[prev<0?i:prev])+a[i]));
                    }
                    prev=i;
                } else if(a[i]==0) imputedZero++;
            }
            require(prev>=0);
            for(int j=prev+1;j<N;j++) require(a[j]==a[prev]);
            missing+=gaps;
            if(gaps>517) overHalf++;
            if(gaps>930.6) over90++;
            for(int k=0;k<limits.length;k++) if(peak>=limits[k]) people[k]++;
            if(clipped) affectedVariant++;
            double m=avg(a),v=0;
            for(double value:a) v+=Math.pow(value-m,2);
            double ceiling=m+2*Math.sqrt(v/N);
            for(int i=0;i<N;i++) require(Math.abs(b[i]-Math.min(a[i],ceiling))<=1e-10*Math.max(1,ceiling));
            for(int j=0;j<17;j++) {
                double before=Double.parseDouble(records[5].get(j+2));
                double after=Double.parseDouble(records[2].get(j+2));
                double alt=Double.parseDouble(records[3].get(j+2));
                require(Float.isFinite((float)after)&&Float.isFinite((float)alt));
                if(before!=after) dd[j]++;
                if((float)before!=(float)after) fd[j]++;
            }
            if(rows%37==0 || rows==36011) {verify(a,records[3]); verify(b,records[2]);}
            if(++rows%9000==0) System.out.println(rows);
        }
        require(rows==36012 && seen.equals(access.assignments().keySet()));
        for(var csv:list) {require(!csv.iterator().hasNext());csv.close();}
        System.out.println("variant="+variant+" consumers="+affectedVariant+" clippedObserved="+clippedObserved+
                " imputedZero="+imputedZero+" gapZero="+gapZero);
        System.out.println(Arrays.toString(dd));
        System.out.println(Arrays.toString(fd));
        System.out.println("checks="+checks+" scaled max errors="+Arrays.toString(errors));
        for(double error:errors) require(error<1e-8);
        System.out.printf("missing=%d overHalf=%d over90=%d largest=%s before=%s after=%s mask=%c%n",
                missing,overHalf,over90,largest,original,capped,origin);
        for(int k=0;k<limits.length;k++) System.out.printf("delta>=%d cells=%d observed=%d consumers=%d%n",
                limits[k],events[k],measured[k],people[k]);
        System.out.println("PASS");
    }
}
